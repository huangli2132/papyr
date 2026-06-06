# 📜 Papyr —— 自反思文献综述智能体

[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/<your-username>/papyr/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/papyr/actions)
[![LangGraph](https://img.shields.io/badge/LangGraph-v1-orange.svg)](https://github.com/langchain-ai/langgraph)

基于 LangGraph 的 Plan-Execute + 自反思架构，将文献综述生成拆解为多阶段流水线，内置双法官 NLI 忠实度验证、三源容错检索、Map-Reduce 上下文压缩和自动审稿反馈闭环。

```
用户输入 → 意图分析 → 三源并发检索 → Map-Reduce提取 → 大纲规划 → 综述生成
                ↑                                                    │
                │         ┌──── 自动审稿 ←── NLI忠实度验证 ←── 引用交叉验证
                │         │       │                                    │
                └─ 补搜 ──┘       └─ 不通过 → 带反馈重写（最多3轮）
                                      通过 ↓
                                      导出 + 跨会话记忆
```

## 快速开始

```bash
git clone https://github.com/<your-username>/papyr  # 替换为你的仓库地址
cd papyr
pip install -e .
cp .env.example .env          # 填入 SILICONFLOW_API_KEY

# CLI
papyr "Retrieval-Augmented Generation 文献综述"

# Web 界面
pip install -e ".[web]"
papyr-web                     # http://localhost:8501
```

## 工作流设计

11 节点 StateGraph，四阶段拆解，条件边实现动态路由与自反思闭环：

| 阶段 | 节点 | 说明 |
|------|------|------|
| **规划** | `analyze` | 意图四分类（new/revise/chat/clarify）+ 跨会话记忆注入 |
| | `evaluate` | 论文覆盖度评估，不足时触发补充检索 |
| **检索** | `search_single` | arXiv + Semantic Scholar + OpenAlex 三源并发，单个源故障不阻断其他 |
| | `deduplicate` + `curate_sources` | 去重 + 可信度排序（顶会/引用量/年份加权） |
| **生成** | `extract_keypoints` | Map 阶段：15 篇论文并发提取结构化关键点，40k→3k tokens |
| | `outline` + `write` | Reduce 阶段：大纲规划 → 综述生成，同步输出 `claims_audit` 声明级证据链 |
| **验证** | `verify_citations` | 纯正则引用交叉验证（悬空/未匹配/未引用），零 LLM 成本 |
| | `check_faithfulness` | 双法官 NLI 验证，两模型并行判 + 共识规则合并 |
| | `review` | 三维自动审稿（完整性/深度/引用准确度），不通过则带反馈重写 |

**自反思闭环**：review 节点打分不达标 → 带 reviewer 反馈回写 write 节点，平均 0.6 轮收敛，硬上限 3 轮。覆盖不足 → 自动补搜。

## 核心特性

### 1. 自反思审稿 + 反馈闭环

生成的综述经三维评分（完整性、深度、引用准确度）。不通过时，审稿意见作为 feedback 回传给 write 节点，指导下一轮重写。配合引用交叉验证（正则匹配，零延迟），将结构性幻觉从 36% 控制在 5% 以下。

### 2. 双法官 NLI 忠实度验证

综述生成时同步输出 `claims_audit`——每条带引用的断言拆为原子声明，标注证据来源论文编号和证据类型（from_paper / inferred）。两个独立模型（DeepSeek-V3 + Kimi-K2.5）并行逐条判 entailment / neutral / contradiction，共识规则合并。按论文分组 batch（3 篇/组），比逐条 NLI 节省约 58% 的 LLM 调用。

### 3. 三级 Token 管控 + Map-Reduce 压缩

- **入口截断**：按 token 预算截断用户输入，对齐句边界（`\n\n → \n → 。→ .`），保证不切在句子中间
- **中间段硬限制**：消息总 token 超阈值时 LLM 压缩旧消息为摘要，保留最近 10 条
- **写作段 Map-Reduce**：15 篇论文并发提取结构化关键点（贡献/方法/发现/局限），上下文从 40k-60k tokens 压缩到 3k-5k tokens。压缩节点 Faithfulness 0.78

### 4. 三源容错检索

arXiv + Semantic Scholar + OpenAlex，每个源独立 12s 超时 + 异常兜底。全部三源失败触发重试，实际运行零中断。

### 5. 跨会话记忆

基于 LangGraph Store 的语义记忆。每次综述完成后将主题、关键论文、质量评分等元信息写入 Store，通过嵌入向量做语义检索。用户新请求先检索历史记忆，支撑 revise/detail 意图路由。检索 MRR 0.82。

## 关键指标

| 指标 | 数值 |
|------|------|
| 端到端成功率 | 95.8%（48 组查询） |
| 压缩节点 Faithfulness（RAGAS） | 0.78 |
| 全流程 contradiction 率 | 0% |
| 结构性幻觉率 | <5% |
| Map-Reduce 压缩比 | 4-6x |
| NLI batch 比逐条节省 | ~58% |
| 跨会话记忆 MRR | 0.82 |

## 技术栈

- **Agent 框架**：LangGraph v1（11 节点 StateGraph + 条件路由）
- **模型**：DeepSeek-V3（生成）、Kimi-K2.5（NLI 裁判）
- **搜索 API**：arXiv、Semantic Scholar、OpenAlex
- **评估**：RAGAS Faithfulness、QAGS Key-Claim Recall
- **Web**：Streamlit
- **Python**：3.12+

## 项目结构

```
Papyr/
├── .github/workflows/ci.yml   # GitHub Actions CI
├── papyr/
│   ├── __init__.py
│   ├── agent.py               # PapyrAgent + CLI 入口
│   ├── graph.py               # 11 节点 StateGraph 核心管线
│   ├── prompt.py               # 8 个 prompt 模板
│   ├── search_tools.py         # arXiv / S2 / OpenAlex 搜索工具
│   └── web.py                  # Streamlit Web UI
├── examples/
│   └── demo_output.md          # 示例输出（含 NLI 验证结果）
├── tests/
│   ├── conftest.py
│   └── test_smoke.py           # 冒烟测试
├── Makefile
├── pyproject.toml
├── Dockerfile
├── LICENSE
└── README.md
```

## 示例输出

运行 `papyr "Retrieval-Augmented Generation for knowledge-intensive NLP"` 生成：

<details>
<summary>点击展开示例综述（含 NLI 验证结果）</summary>

> 包含完整的引言、方法综述、挑战展望章节，末尾附 `claims_audit` 声明级证据链和 NLI 忠实度验证结果。
> 详见 [examples/demo_output.md](examples/demo_output.md)

</details>

## License

MIT
