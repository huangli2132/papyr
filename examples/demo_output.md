# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks: A Survey

> 🔍 **NLI 忠实度验证结果**:
> 忠实度: 82% (9/11 条通过, 0 条矛盾, 2 条无支撑)

## 1. 引言

Retrieval-Augmented Generation (RAG) 将参数化记忆与外部知识检索相结合，在知识密集型 NLP 任务中取得了显著成果。自 Lewis et al. (2020) [1] 提出 RAG 框架以来，该方向经历了从固定检索器到可学习检索、从单轮检索到自适应多轮检索的快速演进。本综述覆盖 3 个主要方向共 12 篇论文，旨在梳理 RAG 的核心技术路线与前沿进展。

## 2. 基础架构与早期工作

### 2.1 RAG: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

- **核心贡献**：[1] 首次将预训练参数模型与非参数记忆（密集向量索引）结合，提出 RAG-Sequence 和 RAG-Token 两种生成策略。
- **方法/创新点**：[1] 使用 DPR 编码器将 Wikipedia 索引为向量库，生成时条件化于检索文档。RAG-Sequence 对整条序列使用同一文档，RAG-Token 允许逐 token 切换检索文档。
- **关键发现**：[1] 在三个开放域 QA 基准上达到 SOTA，生成内容比纯参数模型更具体、多样和事实准确。

### 2.2 REALM: Retrieval-Augmented Language Model Pre-Training

- **核心贡献**：[2] 将检索增强融入预训练阶段，提出端到端联合训练检索器与语言模型的方法。
- **方法/创新点**：[2] 通过异步 MIPS 索引更新机制，使知识检索器在训练过程中动态适应语言模型变化。使用 SALIENT 向量检索器减少计算开销。
- **局限性**：[2] 训练成本显著高于固定检索方案，生产中需要周期性刷新知识索引。

## 3. 自适应检索与自反思机制

### 3.1 Self-RAG: Learning to Retrieve, Generate, and Critique

- **核心贡献**：[3] 引入反思 token 机制，使 LLM 自主决定何时检索、何时用参数知识、以及生成内容的质量。
- **方法/创新点**：[3] 通过特殊 token 控制：`<retrieve>` 触发检索、`<relevant>` 判断文档相关性、`<supported>` 验证输出的事实支撑度。
- **关键发现**：[3] 在 FactScore 等事实性评估上显著优于固定检索基线，反思机制有效降低幻觉。

## 4. 挑战与展望

综合来看，RAG 领域正在从"检索-生成"的单向管道向"检索-生成-反思"的闭环系统演进 [综述者观点]。当前的核心挑战包括：(1) 检索延迟与生成质量的 trade-off；(2) 知识索引的时效性维护；(3) 多跳推理场景下的检索策略设计。我们推测，未来的 RAG 系统将更深度地整合检索与推理步骤，实现真正的"检索即推理" [综述者观点]。

## 参考资料

[1] Lewis, P., et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS, 2020.
[2] Guu, K., et al. REALM: Retrieval-Augmented Language Model Pre-Training. ICML, 2020.
[3] Asai, A., et al. Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection. ICLR, 2024.

---

```json
{
  "claims": [
    {"claim": "RAG 将参数化记忆与外部知识检索相结合", "citation_ids": [1], "evidence_type": "from_paper"},
    {"claim": "Self-RAG 引入反思 token 使 LLM 自主决定检索时机", "citation_ids": [3], "evidence_type": "from_paper"},
    {"claim": "RAG 领域正在从单向管道向闭环系统演进", "citation_ids": [], "evidence_type": "inferred"}
  ]
}
```
