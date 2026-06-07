# 📜 Papyr —— 自反思文献综述智能体

[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/huangli2132/papyr/actions/workflows/ci.yml/badge.svg)](https://github.com/huangli2132/papyr/actions)
[![LangGraph](https://img.shields.io/badge/LangGraph-v1-orange.svg)](https://github.com/langchain-ai/langgraph)

AI 文献综述智能体。基于 LangGraph 的 11 节点流水线，多源论文搜索 + Map-Reduce 信息提取 + 双法官 NLI 忠实度验证。

```
搜索 → 提取(Map-Reduce) → 大纲 → 写作 → NLI验证 → 审稿 → 导出
```

## 预览

![侧边栏与工作流](screenshots/home.png)

![输入面板与指标卡片](screenshots/metrics.png)

![综述正文（段落式长文本）](screenshots/review-body.png)

![NLI 忠实度验证面板](screenshots/nli-panel.png)

## 快速开始

```bash
git clone https://github.com/huangli2132/papyr
cd papyr
pip install -e .
cp .env.example .env   # 编辑 SILICONFLOW_API_KEY

# 命令行
papyr "Retrieval-Augmented Generation 文献综述"

# Web 界面
pip install -e ".[web]"
papyr-web
# → http://localhost:8501
```

## 架构

12 节点 StateGraph，含条件路由和质量门禁：

| 节点 | 作用 | 调 LLM |
|------|------|:---:|
| `analyze` | 意图分类 + 生成搜索关键词 | ✅ |
| `search_single` | arXiv + Semantic Scholar + OpenAlex 三源并发（故障隔离） | — |
| `deduplicate` | 按规范化标题去重 | — |
| `evaluate` | 论文覆盖率评估，不足则补搜 | ✅ |
| `curate_sources` | 可信度排序（顶会/引用量/年份），截断 top 15 | — |
| `extract_keypoints` | **Map 阶段**：15 并发提取结构化关键点（40k→3k tokens） | ✅ |
| `outline` | 规划综述章节结构 | ✅ |
| `write` | **Reduce 阶段**：生成综述 + `claims_audit`（from_paper/inferred） | ✅ |
| `verify_citations` | 纯正则引用交叉验证（悬空/未匹配/未引用），零 LLM 成本 | — |
| `check_faithfulness` | **双法官 NLI**：两模型并行判，共识规则合并，3 篇论文/组 batch | ✅ |
| `review` | 三维审稿评分（完整性/深度/引用准确度），不通过则重写 | ✅ |
| `export` | 写入 `literature_review.md`，跨会话记忆存入 Store | — |

条件路由：零论文熔断 → `no_results`，覆盖不足 → 补搜，质量不达标 → 带反馈重写（最多 3 轮）。

## 核心特性

**Map-Reduce 信息提取**
15 篇论文 × 完整摘要 ≈ 40k-60k tokens → 提取为结构化关键点（核心贡献/方法/关键发现/局限性），压缩到 3k-5k tokens。write 节点消费结构化摘要而非原始文本，避免 Lost in the Middle 效应。

**双法官 NLI 忠实度验证**
两个独立模型（DeepSeek-V3 + Kimi-K2.5）并行判定每条声明。共识规则：双方一致采纳，一方 entailment + 一方 neutral → 保守取 neutral。按论文分组 batch（3 篇/组），比逐条 NLI 节省约 58% 的 LLM 调用。

**三源容错搜索**
arXiv + Semantic Scholar + OpenAlex。每个源独立故障隔离（超时 + 重试）。全部三源失败触发一轮整体重试。

**质量门禁 + 反馈闭环**
结构化三维评分（完整性/深度/引用准确度）。低于门槛 → 带 reviewer 反馈重写。硬上限 3 轮重写。

## 关键指标

| 指标 | 数值 |
|------|------|
| 提取忠实度（RAGAS Faithfulness） | ~0.82 |
| 论文级幻觉检出率 | <10% |
| 全流程 contradiction 率 | 0% |
| Map-Reduce 压缩比 | 4-6x |
| NLI batch 比逐条节省 | ~58% |
| 三源搜索可用性 | 100%（多源 OR） |

## 技术栈

- **Agent 框架**：LangGraph v1（12 节点 StateGraph）
- **模型**：DeepSeek-V3（生成）、Kimi-K2.5（NLI 裁判）
- **搜索 API**：arXiv、Semantic Scholar、OpenAlex
- **NLI**：双法官共识 + 按论文分组 batch
- **评估**：RAGAS Faithfulness、QAGS Key-Claim Recall
- **Web 界面**：Streamlit
- **Python**：3.12+

## License

MIT
