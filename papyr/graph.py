"""Papyr literature review pipeline — 12-node LangGraph StateGraph.

Adapted from Yuxi ScholarAgent. All Yuxi-framework dependencies replaced with
standalone equivalents (ChatOpenAI, pathlib, stdlib logging).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os as _os
import re
import time
import uuid
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Annotated, NotRequired

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.chat_agent_executor import AgentState
from langgraph.types import Send

from .prompt import (
    ANALYZE_PROMPT, CHAT_PROMPT, CLAIM_NLI_BATCH_PROMPT, EVALUATE_PROMPT,
    EXTRACT_KEYPOINTS_PROMPT, OUTLINE_PROMPT, REVIEW_PROMPT, WRITE_PROMPT,
)
from .search_tools import arxiv_search, openalex_search, semantic_scholar_search

logger = logging.getLogger(__name__)

# Output directory for generated literature reviews
OUTPUT_DIR = Path(_os.getenv("PAPYR_OUTPUT_DIR", "./outputs"))

# Default model specs (override via env vars)
DEFAULT_GENERATE_MODEL = _os.getenv("PAPYR_GENERATE_MODEL", "siliconflow/Pro/deepseek-ai/DeepSeek-V3")
DEFAULT_JUDGE_MODEL = _os.getenv("PAPYR_JUDGE_MODEL", "siliconflow/Pro/moonshotai/Kimi-K2.5")


# ── Module-level metrics (for benchmark instrumentation) ──────────────────

def _merge_papers(existing: list[dict] | None, new: list[dict] | None) -> list[dict]:
    """Reducer: accumulate raw papers from parallel search_single nodes."""
    return (existing or []) + (new or [])


_SEARCH_METRICS: list[dict] = []
_RE_SEARCH_TRIGGERED: bool = False


def _clear_search_metrics():
    global _RE_SEARCH_TRIGGERED
    _SEARCH_METRICS.clear()
    _RE_SEARCH_TRIGGERED = False


_TOKEN_USAGE: list[dict] = []


def _record_token_usage(result, node_name: str):
    try:
        usage = getattr(result, "usage_metadata", None)
        if usage:
            _TOKEN_USAGE.append({
                "node": node_name,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            })
    except Exception:
        pass


def _clear_token_usage():
    _TOKEN_USAGE.clear()


_STORE_HIT: bool = False


def _clear_store_hit():
    global _STORE_HIT
    _STORE_HIT = False


_NODE_LATENCY: list[dict] = []


def _clear_node_latency():
    _NODE_LATENCY.clear()


# Lazy-init second judge for NLI cross-validation
_FAITHFULNESS_JUDGE = None


def _get_faithfulness_judge():
    """Lazy-init the NLI judge model (separate from the generate model)."""
    global _FAITHFULNESS_JUDGE
    if _FAITHFULNESS_JUDGE is None:
        provider, model = DEFAULT_JUDGE_MODEL.split("/", maxsplit=1)
        api_key, base_url = _resolve_provider(provider)
        _FAITHFULNESS_JUDGE = ChatOpenAI(
            model=model, api_key=api_key, base_url=base_url, temperature=0,
        )
    return _FAITHFULNESS_JUDGE


def _resolve_provider(provider: str) -> tuple[str, str]:
    """Map provider short name to API key env var + base URL."""
    provider_map = {
        "siliconflow": ("SILICONFLOW_API_KEY", "https://api.siliconflow.cn/v1"),
        "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com/v1"),
        "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    }
    env_var, base_url = provider_map.get(provider, (f"{provider.upper()}_API_KEY", f"https://api.{provider}.com/v1"))
    api_key = _os.getenv(env_var, "")
    return api_key, base_url


def _load_chat_model(model_spec: str) -> ChatOpenAI:
    """Create a ChatOpenAI instance from a 'provider/model' spec string."""
    provider, model = model_spec.split("/", maxsplit=1)
    api_key, base_url = _resolve_provider(provider)
    return ChatOpenAI(model=model, api_key=api_key, base_url=base_url, temperature=0)


# ── State ────────────────────────────────────────────────────────────────

class ScholarState(AgentState):
    """State flowing through the literature review pipeline."""
    user_query: NotRequired[str]
    intent: NotRequired[str]
    search_queries: list[str]
    searched_queries: list[str]
    raw_papers: Annotated[list[dict], _merge_papers]
    papers: list[dict]
    coverage_gaps: list[str]
    outline: dict | None
    review_content: str | None
    reviewer_feedback: str | None
    review_attempts: int
    needs_more_papers: NotRequired[bool]
    retrieved_knowledge: list[dict]
    citation_issues: list[str]
    review_scores: dict | None
    paper_summaries: NotRequired[list[dict]]
    claims: NotRequired[list[dict]]
    nli_results: NotRequired[list[dict]]
    faithfulness_score: NotRequired[float]


# ── JSON parsing ──────────────────────────────────────────────────────────

def _parse_json(text: str) -> dict | list:
    """Extract the first JSON object/array from LLM output."""
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```", "", text)
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        s = text.find(start_char)
        e = text.rfind(end_char)
        if s != -1 and e > s:
            try:
                return json.loads(text[s: e + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No valid JSON found in: {text[:200]}")


# ── Token estimation & truncation ─────────────────────────────────────────

def _estimate_tokens(text: str, chars_per_token: float = 2.8) -> int:
    """Estimate token count. DeepSeek series ~2.5-3.0 chars/token for mixed CN/EN."""
    return max(1, int(len(text) / chars_per_token))


def _truncate_by_token_budget(text: str, max_tokens: int, head_ratio: float = 0.6) -> str:
    """Truncate text to token budget, aligning to sentence boundaries."""
    if _estimate_tokens(text) <= max_tokens:
        return text

    head_chars = int(len(text) * head_ratio * max_tokens / _estimate_tokens(text))
    tail_chars = int(len(text) * (1 - head_ratio) * max_tokens / _estimate_tokens(text))

    head_text = text[:head_chars]
    for sep in ("\n\n", "\n", "。", ". "):
        idx = head_text.rfind(sep)
        if idx > head_chars * 0.7:
            head_text = text[: idx + len(sep)]
            break

    tail_start = len(text) - tail_chars
    for sep in ("\n\n", "\n", "。", ". "):
        idx = text.find(sep, tail_start)
        if idx >= 0:
            tail_text = text[idx + len(sep):]
            break
    else:
        tail_text = text[tail_start:]

    return head_text + "\n\n...中间内容已省略...\n\n" + tail_text


def _build_review_context(state: ScholarState, max_content_chars: int = 6000) -> str:
    """Build multi-turn review context, controlling token consumption."""
    parts = []

    review_content = state.get("review_content", "")
    if review_content:
        parts.append(f"## 已生成的文献综述（截断）\n{_truncate_by_token_budget(review_content, 2000)}")

    summaries = state.get("paper_summaries", [])
    if summaries:
        entries = []
        for i, s in enumerate(summaries[:10]):
            entries.append(
                f"[{i + 1}] **{s.get('title', '')}**\n"
                f"  贡献: {s.get('core_contribution', '')}\n"
                f"  方法: {s.get('method', '')}\n"
                f"  发现: {s.get('key_finding', '')}"
            )
        parts.append(f"## 论文详情（{len(summaries)} 篇，展示前 {min(len(summaries), 10)} 篇）\n" + "\n\n".join(entries))

    return "\n\n".join(parts) if parts else ""


def _maybe_summarize_messages(state: ScholarState, model, max_tokens: int = 20000, keep_recent: int = 10) -> dict | None:
    """Summarize old messages when total tokens exceed threshold."""
    messages = state.get("messages", [])
    if len(messages) <= keep_recent + 5:
        return None

    total = sum(
        _estimate_tokens(m.content) if hasattr(m, "content") and m.content else 0
        for m in messages
    )
    if total <= max_tokens:
        return None

    old = messages[:-keep_recent]
    recent = messages[-keep_recent:]
    old_text = "\n".join(
        f"[{getattr(m, 'type', 'unknown')}] {m.content if hasattr(m, 'content') and m.content else ''}"
        for m in old
    )

    try:
        result = model.invoke([
            SystemMessage("将以下对话历史压缩为一段摘要，保留关键信息。"),
            HumanMessage(old_text),
        ])
        summary_msg = HumanMessage(content=f"对话历史摘要:\n{result.content}")
        _record_token_usage(result, "summarize_messages")
        return {"messages": [summary_msg] + [RemoveMessage(id=m.id) for m in old] + recent}
    except Exception as e:
        logger.warning(f"消息压缩失败: {e}")
        return {"messages": recent}


# ══════════════════════════════════════════════════════════════════════════════
# Node 1: analyze — intent classification + search keyword generation
# ══════════════════════════════════════════════════════════════════════════════

async def _analyze_node(state: ScholarState, config: RunnableConfig, *, model, store=None) -> dict:
    """Classify user intent and generate search queries."""
    t0 = time.time()
    user_query = state.get("user_query", "")
    if not user_query and state.get("messages"):
        last_msg = state["messages"][-1]
        user_query = last_msg.content if hasattr(last_msg, "content") else ""

    # Build context from Store (cross-session memory)
    context_block = ""
    if store is not None:
        user_id = str(config.get("configurable", {}).get("user_id", "unknown"))
        try:
            items = store.search(("scholar", user_id), query=user_query[:1000], limit=3)
            if items:
                global _STORE_HIT
                _STORE_HIT = True
                memory_entries = []
                for item in items:
                    v = item.value
                    memory_entries.append(
                        f"- 主题: {v.get('topic', '')[:80]}\n"
                        f"  论文数: {v.get('key_papers_count', 0)}, 评分: {v.get('review_score', 0)}\n"
                        f"  内容预览: {v.get('content_preview', '')[:150]}"
                    )
                context_block = (
                    "\n\n## 历史记忆——以下是用户历史上已达成的综述成果\n"
                    + "\n\n".join(memory_entries)
                    + "\n\n如果用户消息与上述历史主题相关（如要求修改/追问），请优先判断为 revise 或 chat。"
                )
        except Exception as e:
            logger.debug(f"Store search failed: {e}")

    prompt = ANALYZE_PROMPT.replace("__CONTEXT__", context_block)
    try:
        result = await asyncio.wait_for(
            model.ainvoke([SystemMessage(prompt), HumanMessage(user_query)]),
            timeout=30.0,
        )
        _record_token_usage(result, "analyze")
        data = _parse_json(result.content)
    except Exception as e:
        logger.warning(f"analyze 失败, 默认 new: {e}")
        data = {"instruction": user_query, "intent": "new", "search_queries": [user_query]}

    _NODE_LATENCY.append({"node": "analyze", "latency_ms": (time.time() - t0) * 1000})
    return {
        "user_query": data.get("instruction", user_query),
        "intent": data.get("intent", "new"),
        "search_queries": data.get("search_queries", []),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Node 2: search_single — one source per parallel branch
# ══════════════════════════════════════════════════════════════════════════════

async def _search_single(state: dict) -> dict:
    """Node 2: concurrent search across arXiv + Semantic Scholar + OpenAlex.

    Each source is independently fault-isolated — one failure doesn't block others.
    Retries once on full failure (all 3 sources down or empty).
    """
    t0 = time.time()
    query = state["query"]  # Guaranteed — passed via Send("search_single", {"query": q})

    async def _call_one(name: str, tool_fn, query_str: str) -> tuple[list[dict], bool]:
        """Single-source call with 12s timeout. Returns (papers, ok)."""
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(tool_fn, query_str),
                timeout=12.0,
            )
            papers = result.get("papers", [])
            logger.info(f"[H1] {name} query='{query}' papers={len(papers)}")
            return papers, True
        except Exception as e:
            logger.warning(f"[H1] {name} 失败 query='{query}' err={e}")
            return [], False

    for attempt in range(2):
        ok: dict[str, bool] = {}
        all_papers = []
        results = await asyncio.gather(
            _call_one("arxiv", arxiv_search, query),
            _call_one("semantic_scholar", semantic_scholar_search, query),
            _call_one("openalex", openalex_search, query),
        )
        for (papers, success), name in zip(results, ["arxiv", "semantic_scholar", "openalex"]):
            ok[name] = success
            all_papers.extend(papers)

        if all_papers:
            elapsed_ms = int((time.time() - t0) * 1000)
            logger.info(
                f"[METRIC:search] attempt={attempt + 1} "
                f"arxiv_ok={ok['arxiv']} ss_ok={ok['semantic_scholar']} oa_ok={ok['openalex']} "
                f"papers={len(all_papers)} latency_ms={elapsed_ms} query={query}"
            )
            _SEARCH_METRICS.append({
                "query": query,
                "arxiv_ok": ok["arxiv"],
                "semantic_scholar_ok": ok["semantic_scholar"],
                "openalex_ok": ok["openalex"],
                "multi_source_any": True,
                "total": len(all_papers),
            })
            _NODE_LATENCY.append({"node": "search_single", "latency_ms": elapsed_ms})
            return {"raw_papers": all_papers, "searched_queries": [query]}

        if attempt == 0:
            logger.warning(f"[H1] 全部三源搜索失败 (attempt=1), 1s 后重试: query='{query}'")
            await asyncio.sleep(1)

    # All retries exhausted
    elapsed_ms = int((time.time() - t0) * 1000)
    logger.error(f"[H1] 全部三源搜索失败 (attempt=2 终), query='{query}'")
    _SEARCH_METRICS.append({
        "query": query,
        "arxiv_ok": False, "semantic_scholar_ok": False, "openalex_ok": False,
        "multi_source_any": False, "total": 0,
    })
    _NODE_LATENCY.append({"node": "search_single", "latency_ms": elapsed_ms})
    return {"raw_papers": [], "searched_queries": [query]}


# ══════════════════════════════════════════════════════════════════════════════
# Node 3: deduplicate
# ══════════════════════════════════════════════════════════════════════════════

def _deduplicate_node(state: ScholarState) -> dict:
    """Deduplicate papers by normalized title."""
    t0 = time.time()
    seen = set()
    unique = []
    for p in state.get("raw_papers", []):
        title = (p.get("title") or "").strip().lower()
        if title and title not in seen:
            seen.add(title)
            unique.append(p)
    logger.info(f"[Dedup] {len(state.get('raw_papers', []))} -> {len(unique)}")
    _NODE_LATENCY.append({"node": "deduplicate", "latency_ms": (time.time() - t0) * 1000})
    return {"papers": unique}


# ══════════════════════════════════════════════════════════════════════════════
# Node 4: evaluate — coverage assessment
# ══════════════════════════════════════════════════════════════════════════════

async def _evaluate_node(state: ScholarState, *, model) -> dict:
    """Evaluate whether collected papers sufficiently cover the topic."""
    t0 = time.time()
    papers = state.get("papers", [])
    if len(papers) < 5:
        _NODE_LATENCY.append({"node": "evaluate", "latency_ms": (time.time() - t0) * 1000})
        return {"coverage_gaps": ["论文数量不足"], "search_queries": state.get("search_queries", [])}

    papers_text = "\n".join(
        f"- [{i+1}] {p.get('title', '')} ({p.get('source', '')})"
        for i, p in enumerate(papers)
    )
    try:
        result = await asyncio.wait_for(
            model.ainvoke([
                SystemMessage(EVALUATE_PROMPT),
                HumanMessage(f"研究主题: {state.get('user_query', '')}\n论文列表:\n{papers_text}"),
            ]),
            timeout=30.0,
        )
        _record_token_usage(result, "evaluate")
        data = _parse_json(result.content)
    except Exception as e:
        logger.warning(f"evaluate 失败: {e}")
        data = {"sufficient": len(papers) >= 10, "gaps": [], "additional_queries": []}

    new_queries = state.get("search_queries", []) + data.get("additional_queries", [])
    _NODE_LATENCY.append({"node": "evaluate", "latency_ms": (time.time() - t0) * 1000})
    return {
        "coverage_gaps": data.get("gaps", []),
        "search_queries": new_queries,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Node 5.0: curate_sources — credibility sort + top-15 cutoff
# ══════════════════════════════════════════════════════════════════════════════

def _paper_credibility(p: dict) -> float:
    score = 0.0
    venue = (p.get("venue") or "").lower()
    if any(v in venue for v in ["nature", "science", "cell", "neurips", "icml", "acl", "cvpr", "iclr"]):
        score += 3.0
    elif venue and "arxiv" not in venue and "preprint" not in venue:
        score += 1.5
    elif venue:
        score += 0.5
    pub = p.get("published", "")
    year = int(pub[:4]) if pub and len(pub) >= 4 else (p.get("year") or 0)
    score += max(0, (year - 2015)) / 3.0
    if p.get("abstract"):
        score += 1.0
    citations = p.get("citation_count")
    if citations is not None:
        if citations > 100:
            score += 2.0
        elif citations > 10:
            score += 1.0
        elif citations > 0:
            score += 0.3
    if p.get("tldr"):
        score += 0.5
    return score


def _curate_sources_node(state: ScholarState) -> dict:
    """Sort papers by credibility, take top 15."""
    t0 = time.time()
    before = len(state.get("papers", []))
    papers = sorted(state.get("papers", []), key=_paper_credibility, reverse=True)
    after = len(papers[:15])
    if before > 15:
        logger.info(f"[Curate] 截断: {before} -> top {after}")
    _NODE_LATENCY.append({"node": "curate_sources", "latency_ms": (time.time() - t0) * 1000})
    return {"papers": papers[:15]}


# ══════════════════════════════════════════════════════════════════════════════
# Node 5.5: extract_keypoints — Map phase of Map-Reduce
# ══════════════════════════════════════════════════════════════════════════════

async def _extract_keypoints_node(state: ScholarState, *, model) -> dict:
    """Map phase: extract structured keypoints from each paper concurrently.

    15 papers × full abstract ≈ 40k-60k tokens → 3k-5k tokens after extraction.
    The write node consumes these structured keypoints instead of raw abstracts,
    avoiding Lost in the Middle effects.
    """
    t0 = time.time()
    papers = state.get("papers", [])
    if not papers:
        _NODE_LATENCY.append({"node": "extract_keypoints", "latency_ms": (time.time() - t0) * 1000})
        return {"paper_summaries": []}

    async def _extract_one(paper: dict) -> dict:
        meta = {
            "title": paper.get("title", ""),
            "authors": ", ".join(paper.get("authors", [])[:5]),
            "venue": paper.get("venue", ""),
            "year": paper.get("year", "") or (paper.get("published", "") or "")[:4],
            "abstract": paper.get("abstract", ""),
        }
        try:
            result = await asyncio.wait_for(
                model.ainvoke([
                    SystemMessage(EXTRACT_KEYPOINTS_PROMPT),
                    HumanMessage(json.dumps(meta, ensure_ascii=False)),
                ]),
                timeout=30.0,
            )
            _record_token_usage(result, "extract_keypoints")
            data = _parse_json(result.content)
            return {
                "title": data.get("title", paper.get("title", "")),
                "core_contribution": data.get("core_contribution", "未提及"),
                "method": data.get("method", "未提及"),
                "key_finding": data.get("key_finding", "未提及"),
                "limitation": data.get("limitation", "未提及"),
            }
        except Exception as e:
            logger.warning(f"[Extract] '{paper.get('title', '')[:60]}' 失败: {e}")
            abstract = paper.get("abstract", "")
            return {
                "title": paper.get("title", ""),
                "core_contribution": abstract[:300] if abstract else "未提及",
                "method": "未提及",
                "key_finding": "未提及",
                "limitation": "未提及",
            }

    tasks = [_extract_one(p) for p in papers]
    summaries = await asyncio.gather(*tasks)
    valid = [s for s in summaries if s.get("title")]
    logger.info(f"[Extract] 完成: {len(valid)}/{len(papers)} 篇成功提取")
    _NODE_LATENCY.append({"node": "extract_keypoints", "latency_ms": (time.time() - t0) * 1000})
    return {"paper_summaries": valid}


# ══════════════════════════════════════════════════════════════════════════════
# Node 6: retrieve_knowledge — optional RAG (no-op in standalone mode)
# ══════════════════════════════════════════════════════════════════════════════

async def _retrieve_knowledge_node(state: ScholarState, config: RunnableConfig) -> dict:
    """Optional RAG node. Returns empty in standalone mode.

    Override this to plug in your own knowledge base retrieval.
    """
    t0 = time.time()
    _NODE_LATENCY.append({"node": "retrieve_knowledge", "latency_ms": (time.time() - t0) * 1000})
    return {"retrieved_knowledge": []}


# ══════════════════════════════════════════════════════════════════════════════
# Node 7: outline — plan chapter structure
# ══════════════════════════════════════════════════════════════════════════════

async def _outline_node(state: ScholarState, *, model) -> dict:
    """Plan the review chapter structure from extracted keypoints."""
    t0 = time.time()
    summaries = state.get("paper_summaries", [])
    papers_json = json.dumps(summaries, ensure_ascii=False)
    try:
        result = await asyncio.wait_for(
            model.ainvoke([
                SystemMessage(OUTLINE_PROMPT),
                HumanMessage(f"研究主题：{state.get('user_query', '')}\n\n论文列表：\n{papers_json}"),
            ]),
            timeout=60.0,
        )
        _record_token_usage(result, "outline")
        outline = _parse_json(result.content)
    except Exception as e:
        logger.warning(f"outline 失败: {e}")
        outline = {"title": state.get("user_query", ""), "sections": []}

    _NODE_LATENCY.append({"node": "outline", "latency_ms": (time.time() - t0) * 1000})
    return {"outline": outline}


# ══════════════════════════════════════════════════════════════════════════════
# Node 8: write — generate review with claims_audit
# ══════════════════════════════════════════════════════════════════════════════

async def _write_node(state: ScholarState, *, model) -> dict:
    """Reduce phase: write literature review from structured keypoints."""
    t0 = time.time()
    summaries = state.get("paper_summaries", [])
    outline = state.get("outline") or {}
    feedback = state.get("reviewer_feedback", "")

    papers_text = json.dumps(summaries, ensure_ascii=False)
    outline_text = json.dumps(outline, ensure_ascii=False)

    system_msg = SystemMessage(WRITE_PROMPT)
    user_parts = [
        f"研究主题：{state.get('user_query', '')}\n\n大纲：\n{outline_text}\n\n论文：\n{papers_text}",
    ]
    if feedback:
        user_parts.insert(0, f"上一轮审稿反馈：\n{feedback}")

    try:
        result = await asyncio.wait_for(
            model.ainvoke([system_msg, HumanMessage("\n\n".join(user_parts))]),
            timeout=300.0,
        )
        _record_token_usage(result, "write")
        content = result.content
    except Exception as e:
        logger.error(f"write 失败: {e}")
        content = f"# 文献综述生成失败\n\n错误: {e}"

    _NODE_LATENCY.append({"node": "write", "latency_ms": (time.time() - t0) * 1000})
    return {"review_content": content, "review_attempts": state.get("review_attempts", 0) + 1}


# ══════════════════════════════════════════════════════════════════════════════
# Node 9: verify_citations — structural citation cross-validation (regex, no LLM)
# ══════════════════════════════════════════════════════════════════════════════

def _verify_citations_node(state: ScholarState) -> dict:
    """Verify citations structurally: dangling refs, unmatched refs, uncited refs.

    Zero-cost validation — uses pure regex, no LLM calls.
    """
    t0 = time.time()
    content = state.get("review_content", "") or ""
    papers = state.get("papers", [])

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9一-鿿]", "", s.lower().strip())

    # Locate reference section
    ref_section = ""
    for marker in ["## 参考资料", "## Reference", "## References"]:
        idx = content.rfind(marker)
        if idx >= 0:
            ref_section = content[idx:]
            break

    # Parse reference entries: [N] text
    ref_map: dict[int, str] = {}
    if ref_section:
        for line in ref_section.split("\n"):
            m = re.match(r"^\[(\d+)\]\s*(.+)", line.strip())
            if m:
                ref_map[int(m.group(1))] = m.group(2).strip()

    # Extract citation numbers from body
    body = content[:content.rfind(ref_section)] if ref_section else content
    cited_nums: set[int] = set()
    for m in re.finditer(r"\[(\d+(?:[,-]\d+)*)\]", body):
        for part in m.group(1).split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-", 1)
                cited_nums.update(range(int(lo), int(hi) + 1))
            elif part.isdigit():
                cited_nums.add(int(part))

    issues = []

    # Dangling: cited in body but missing from ref list
    dangling = cited_nums - set(ref_map.keys())
    if dangling:
        issues.append(f"正文引用但参考文献缺失: [{', '.join(map(str, sorted(dangling)))}]")

    # Unmatched: ref entries that don't match any real paper
    paper_norms = {_norm(p["title"]): p for p in papers if p.get("title")}
    unmatched = []
    for num, ref_text in sorted(ref_map.items()):
        title_part = ref_text.split(",")[0].split("(")[0].strip()
        title_norm = _norm(title_part)
        if len(title_norm) < 15:
            continue
        if not any(title_norm in pn or pn in title_norm for pn in paper_norms):
            unmatched.append(f"[{num}] {title_part[:80]}")
    if unmatched:
        issues.append(f"参考文献条目未匹配到真实论文: {'; '.join(unmatched)}")

    # Uncited: in ref list but never cited in body
    uncited = set(ref_map.keys()) - cited_nums
    if uncited:
        issues.append(f"参考文献未被正文引用: [{', '.join(map(str, sorted(uncited)))}]")

    content_warned = content
    if issues:
        content_warned += "\n\n> ⚠️ 引用核查提醒:\n"
        for iss in issues:
            content_warned += f"> - {iss}\n"

    logger.info(f"[Verify] 引用问题: {len(issues)} 个")
    _NODE_LATENCY.append({"node": "verify_citations", "latency_ms": (time.time() - t0) * 1000})
    return {"citation_issues": issues, "review_content": content_warned}


# ══════════════════════════════════════════════════════════════════════════════
# Node 9.5: check_faithfulness — NLI verification with dual-judge consensus
# ══════════════════════════════════════════════════════════════════════════════

def _parse_claims_from_review(content: str) -> list[dict]:
    """Extract claims_audit JSON block from review content."""
    for m in re.finditer(r"```(?:json)?\s*\n?(.*?)```", content, re.DOTALL):
        block = m.group(1).strip()
        if '"claims"' in block or '"claims_audit"' in block:
            try:
                data = json.loads(block)
                if "claims" in data:
                    return data["claims"]
                if "claims_audit" in data:
                    return data["claims_audit"]
            except json.JSONDecodeError:
                continue
    try:
        s = content.find('"claims"')
        if s != -1:
            e = content.rfind("]")
            candidate = "{" + content[s:e + 1] + "}"
            data = json.loads(candidate)
            if "claims" in data:
                return data["claims"]
    except json.JSONDecodeError:
        pass
    return []


def _build_citation_paper_lookup(content: str, papers: list[dict]) -> dict[int, dict]:
    """Build {citation_number: paper_dict} from reference section."""
    ref_section = ""
    for marker in ["## 参考资料", "## Reference", "## References"]:
        idx = content.rfind(marker)
        if idx >= 0:
            ref_section = content[idx:]
            break
    if not ref_section:
        return {}

    ref_map: dict[int, str] = {}
    for line in ref_section.split("\n"):
        m = re.match(r"^\[(\d+)\]\s*(.+)", line.strip())
        if m:
            ref_map[int(m.group(1))] = m.group(2).strip()

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9一-鿿]", "", s.lower().strip())

    paper_norms = {_norm(p["title"]): p for p in papers if p.get("title")}
    lookup: dict[int, dict] = {}
    for num, ref_text in ref_map.items():
        title_part = ref_text.split(",")[0].split("(")[0].strip()
        title_norm = _norm(title_part)
        if len(title_norm) < 15:
            continue
        for pn, p in paper_norms.items():
            if title_norm in pn or pn in title_norm:
                lookup[num] = p
                break
    return lookup


async def _check_faithfulness_node(state: ScholarState, *, model) -> dict:
    """NLI faithfulness verification with dual-judge cross-validation.

    Groups claims by cited paper, batches 3 papers per LLM call.
    Two models judge independently; consensus rules reduce false positives.
    """
    t0 = time.time()
    content = state.get("review_content", "") or ""
    papers = state.get("papers", [])
    claims = _parse_claims_from_review(content)

    if not claims:
        logger.info("[Faithfulness] 未解析到 claims_audit JSON, 跳过 NLI")
        _NODE_LATENCY.append({"node": "check_faithfulness", "latency_ms": (time.time() - t0) * 1000})
        return {"claims": [], "nli_results": [], "faithfulness_score": 0.0}

    logger.info(f"[Faithfulness] 解析到 {len(claims)} 条 claim, 开始 batch NLI")

    citation_lookup = _build_citation_paper_lookup(content, papers)
    from_paper_claims = [c for c in claims if c.get("evidence_type") == "from_paper"]

    if not from_paper_claims:
        logger.info("[Faithfulness] 无 from_paper 类型 claim, 跳过 NLI")
        _NODE_LATENCY.append({"node": "check_faithfulness", "latency_ms": (time.time() - t0) * 1000})
        return {"claims": claims, "nli_results": [], "faithfulness_score": 1.0}

    # Group claims by cited paper
    paper_groups: dict[int, dict] = {}
    for idx, claim in enumerate(from_paper_claims):
        for cid in claim.get("citation_ids", []):
            paper = citation_lookup.get(cid)
            if paper and paper.get("abstract"):
                if cid not in paper_groups:
                    paper_groups[cid] = {"paper": paper, "claims": []}
                paper_groups[cid]["claims"].append((idx, claim))

    if not paper_groups:
        logger.info("[Faithfulness] 无可匹配摘要的引用, 跳过 NLI")
        _NODE_LATENCY.append({"node": "check_faithfulness", "latency_ms": (time.time() - t0) * 1000})
        return {"claims": claims, "nli_results": [], "faithfulness_score": 0.0}

    # Batch: 3 papers per group
    paper_ids = list(paper_groups.keys())
    BATCH_SIZE = 3
    batches = [paper_ids[i:i + BATCH_SIZE] for i in range(0, len(paper_ids), BATCH_SIZE)]

    logger.info(f"[Faithfulness] {len(from_paper_claims)} 条 claim → {len(paper_ids)} 篇论文 → {len(batches)} 个 batch")

    async def _check_batch(batch_paper_ids: list[int]) -> list[dict]:
        """Dual-judge NLI for one batch. Consensus: agree→adopt, mixed→neutral."""
        paper_texts = []
        for pid in batch_paper_ids:
            p = paper_groups[pid]["paper"]
            paper_texts.append(
                f"[Paper {pid}] 标题: {p.get('title', '未知')}\n"
                f"摘要: {p.get('abstract', '')[:600]}"
            )

        seen_idx = set()
        claim_texts = []
        claim_idx_map = []
        for pid in batch_paper_ids:
            for orig_idx, claim in paper_groups[pid]["claims"]:
                if orig_idx not in seen_idx:
                    seen_idx.add(orig_idx)
                    claim_texts.append(
                        f"[Claim {len(claim_idx_map)}] 引用论文 [{', '.join(map(str, claim.get('citation_ids', [])))}]\n"
                        f"\"{claim.get('claim', '')}\""
                    )
                    claim_idx_map.append(orig_idx)

        if not claim_texts:
            return []

        batched_content = (
            "== 论文列表 ==\n" + "\n\n".join(paper_texts) + "\n\n"
            "== 待核查的断言 ==\n" + "\n\n".join(claim_texts)
        )
        prompt = CLAIM_NLI_BATCH_PROMPT.format(batched_content=batched_content)

        def _consensus_verdict(v1: str, v2: str) -> tuple[str, str]:
            if v1 == v2:
                return v1, "agree"
            if set([v1, v2]) == {"entailment", "neutral"}:
                return "neutral", "mixed(entail+neutral)"
            if set([v1, v2]) == {"contradiction", "neutral"}:
                return "neutral", "mixed(contra+neutral)"
            if set([v1, v2]) == {"entailment", "contradiction"}:
                return "neutral", "conflict(entail+contra)"
            return "neutral", "unknown"

        def _parse_verdicts(response_content: str) -> list[dict]:
            try:
                data = _parse_json(response_content)
                return data.get("results", [])
            except (ValueError, TypeError):
                return []

        try:
            judge_model = _get_faithfulness_judge()
            msg = [HumanMessage(prompt)]
            primary_task = asyncio.wait_for(model.ainvoke(msg), timeout=60.0)
            judge_task = asyncio.wait_for(judge_model.ainvoke(msg), timeout=60.0)
            primary_result, judge_result = await asyncio.gather(primary_task, judge_task)

            _record_token_usage(primary_result, "faithfulness_nli")
            _record_token_usage(judge_result, "faithfulness_nli_judge")

            primary_verdicts = _parse_verdicts(primary_result.content)
            judge_verdicts = _parse_verdicts(judge_result.content)

            judge_map: dict[int, str] = {
                r.get("claim_idx", -1): r.get("verdict", "neutral")
                for r in judge_verdicts
            }

            mapped = []
            agree_count = 0
            for r in primary_verdicts:
                batch_idx = r.get("claim_idx", -1)
                if not (0 <= batch_idx < len(claim_idx_map)):
                    continue
                orig_idx = claim_idx_map[batch_idx]
                orig_claim = from_paper_claims[orig_idx]
                v_primary = r.get("verdict", "neutral")
                v_judge = judge_map.get(batch_idx, "neutral")
                v_consensus, method = _consensus_verdict(v_primary, v_judge)
                if method == "agree":
                    agree_count += 1
                mapped.append({
                    "claim": orig_claim.get("claim", "")[:120],
                    "citation_ids": orig_claim.get("citation_ids", []),
                    "cited_paper_title": ", ".join(
                        citation_lookup.get(cid, {}).get("title", f"[{cid}]")
                        for cid in orig_claim.get("citation_ids", [])
                        if citation_lookup.get(cid)
                    ) or "未知",
                    "verdict": v_consensus,
                    "reason": r.get("reason", ""),
                    "verdict_primary": v_primary,
                    "verdict_judge": v_judge,
                    "consensus_method": method,
                })
            logger.info(
                f"[Faithfulness] dual-judge batch: {len(mapped)} claims, "
                f"agree={agree_count}, disagree={len(mapped) - agree_count}"
            )
            return mapped
        except Exception as e:
            logger.warning(f"[Faithfulness] dual-judge batch NLI 失败: {e}")
            return [
                {
                    "claim": from_paper_claims[orig_idx].get("claim", "")[:120],
                    "citation_ids": from_paper_claims[orig_idx].get("citation_ids", []),
                    "cited_paper_title": "未知",
                    "verdict": "neutral",
                    "reason": f"dual-judge batch NLI 异常: {str(e)[:80]}",
                    "verdict_primary": "neutral",
                    "verdict_judge": "neutral",
                    "consensus_method": "error",
                }
                for orig_idx in claim_idx_map
            ]

    tasks = [_check_batch(b) for b in batches]
    batch_results = await asyncio.gather(*tasks)

    nli_results = [r for batch in batch_results for r in batch]

    entailed = sum(1 for r in nli_results if r["verdict"] == "entailment")
    total = len(nli_results)
    faithfulness = entailed / total if total > 0 else 1.0

    contradiction_count = sum(1 for r in nli_results if r["verdict"] == "contradiction")
    neutral_count = sum(1 for r in nli_results if r["verdict"] == "neutral")

    logger.info(
        f"[Faithfulness] batch NLI 完成: faithfulness={faithfulness:.2f} "
        f"entailed={entailed} neutral={neutral_count} contradiction={contradiction_count} total={total}"
    )

    enriched = content
    has_issues = contradiction_count > 0 or neutral_count > 0
    if has_issues:
        enriched += "\n\n> 🔍 **NLI 忠实度验证结果**:\n"
        enriched += f"> 忠实度: {faithfulness:.0%} ({entailed}/{total} 条通过, {contradiction_count} 条矛盾, {neutral_count} 条无支撑)\n"
        for r in nli_results:
            if r["verdict"] in ("contradiction", "neutral"):
                enriched += f"> - ⚠️ [{r['verdict']}] 引用 [{', '.join(map(str, r['citation_ids']))}] —— {r['claim']}\n"
                enriched += f">   依据: {r['reason']}\n"

    _NODE_LATENCY.append({"node": "check_faithfulness", "latency_ms": (time.time() - t0) * 1000})
    return {
        "claims": claims,
        "nli_results": nli_results,
        "faithfulness_score": faithfulness,
        "review_content": enriched,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Node 10: review — quality gate
# ══════════════════════════════════════════════════════════════════════════════

async def _review_node(state: ScholarState, *, model) -> dict:
    """Review literature review quality and decide pass/rewrite/more-papers."""
    t0 = time.time()
    content = state.get("review_content", "") or ""
    outline = state.get("outline") or {}
    faithfulness = state.get("faithfulness_score", 0.0)
    citation_issues = state.get("citation_issues", [])

    # Truncate for review
    max_chars = 8000
    if len(content) > max_chars:
        truncated = content[:int(max_chars * 0.7)] + "\n\n...中间内容已省略...\n\n" + content[-int(max_chars * 0.3):]
    else:
        truncated = content

    review_prompt = REVIEW_PROMPT + f"\n\n当前 faithful={faithfulness:.2f}, citation_issues={len(citation_issues)}"

    try:
        result = await asyncio.wait_for(
            model.ainvoke([
                SystemMessage(review_prompt),
                HumanMessage(
                    f"大纲：{json.dumps(outline, ensure_ascii=False)}\n\n"
                    f"综述正文：\n{truncated}"
                ),
            ]),
            timeout=120.0,
        )
        _record_token_usage(result, "review")
        data = _parse_json(result.content)
    except Exception as e:
        logger.warning(f"review 失败: {e}")
        data = {
            "scores": {"completeness": 3, "depth": 3, "citation_accuracy": 3},
            "pass": True,
            "needs_more_papers": False,
            "feedback": "审稿异常，默认通过",
        }

    scores = data.get("scores", {})
    logger.info(
        f"[Review] scores={scores}, pass={data.get('pass')}, "
        f"needs_more={data.get('needs_more_papers')}"
    )
    _NODE_LATENCY.append({"node": "review", "latency_ms": (time.time() - t0) * 1000})
    return {
        "review_scores": scores,
        "needs_more_papers": data.get("needs_more_papers", False),
        "reviewer_feedback": data.get("feedback", ""),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Node 10.5: chat_response — conversational Q&A about existing review
# ══════════════════════════════════════════════════════════════════════════════

async def _chat_response_node(state: ScholarState, *, model) -> dict:
    """Answer user questions about the existing review."""
    t0 = time.time()
    context = _build_review_context(state)
    messages = state.get("messages", [])

    try:
        result = await asyncio.wait_for(
            model.ainvoke([
                SystemMessage(CHAT_PROMPT),
                HumanMessage(f"上下文：\n{context}\n\n用户问题：{messages[-1].content if messages else ''}"),
            ]),
            timeout=60.0,
        )
        _record_token_usage(result, "chat_response")
        reply = AIMessage(content=result.content)
    except Exception as e:
        logger.error(f"chat_response 失败: {e}")
        reply = AIMessage(content=f"抱歉，处理您的问题时出错: {e}")

    _NODE_LATENCY.append({"node": "chat_response", "latency_ms": (time.time() - t0) * 1000})
    return {"messages": [reply]}


# ══════════════════════════════════════════════════════════════════════════════
# Node 11: export — write output file
# ══════════════════════════════════════════════════════════════════════════════

def _export_node(state: ScholarState, config: RunnableConfig, *, store=None) -> dict:
    """Write final review to disk. Store can be None in standalone mode."""
    t0 = time.time()
    content = state.get("review_content", "") or ""

    # Quality checks
    quality_warnings = []
    if len(content) < 500:
        quality_warnings.append("内容过短（< 500 字符）")
    if content.strip():
        headers = re.findall(r"^##\s+\d", content, re.MULTILINE)
        if len(headers) < 2:
            quality_warnings.append("缺少主要章节")
        citations = re.findall(r"\[(\d+(?:,\d+)*)\]", content)
        if len(citations) < 3:
            quality_warnings.append("引用编号不足（< 3 处）")

    if quality_warnings:
        logger.warning(f"[Export] 输出质量问题: {'; '.join(quality_warnings)}")
        content = f"> ⚠️ **输出质量问题**: {'; '.join(quality_warnings)}\n\n{content}"

    # Write to output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    output_file = OUTPUT_DIR / f"literature_review_{thread_id[:8]}.md"
    output_file.write_text(content, encoding="utf-8")
    logger.info(f"[Export] 文件已写入: {output_file}")

    # —— Cross-session memory via LangGraph Store (optional) ——
    if store is not None:
        try:
            user_id = str(config.get("configurable", {}).get("user_id", "unknown"))
            topic = state.get("user_query", "")
            key = str(uuid.uuid4())
            value = {
                "topic": topic,
                "key_papers": [p.get("title", "") for p in state.get("papers", [])[:5]],
                "key_papers_count": len(state.get("papers", [])),
                "review_score": sum((state.get("review_scores") or {}).values()),
                "content_length": len(content),
                "content_preview": content[:500],
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            store.put(("scholar", user_id), key, value)
            logger.info(f"[Export] Store 写入成功: user={user_id}")
        except Exception as e:
            logger.warning(f"[Export] Store 写入失败: {e}")

    # Clean intermediate state
    _NODE_LATENCY.append({"node": "export", "latency_ms": (time.time() - t0) * 1000})
    return {
        "papers": [],
        "raw_papers": [],
        "retrieved_knowledge": [],
        "claims": [],
        "nli_results": [],
        "citation_issues": [],
        "coverage_gaps": [],
        "searched_queries": [],
        "search_queries": [],
        "reviewer_feedback": None,
        "review_scores": None,
        "outline": None,
        "needs_more_papers": False,
        "review_attempts": 0,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Routing functions
# ══════════════════════════════════════════════════════════════════════════════

def _route_after_analyze(state: ScholarState) -> str:
    intent = state.get("intent", "new")
    logger.info(f"[Router] analyze→{intent}")
    if intent == "clarify":
        return END
    if intent == "chat":
        if not state.get("review_content") and not state.get("papers"):
            logger.warning("[Router] chat 但无已有综述, 回退到 clarify")
            return END
        return "chat_response"
    if intent == "revise":
        if not state.get("papers") and not state.get("paper_summaries"):
            logger.warning("[Router] revise 但无 papers/paper_summaries, 回退到 new 路径")
            return "dispatch_searchers"
        return "write"
    return "dispatch_searchers"


def _route_to_searchers(state: ScholarState) -> list[Send]:
    all_q = state.get("search_queries", [])
    done = set(state.get("searched_queries", []))
    new_queries = [q for q in all_q if q not in done]
    logger.info(f"[Router] 分发搜索: total={len(all_q)}, done={len(done)}, new={len(new_queries)}")
    return [Send("search_single", {"query": q}) for q in new_queries]


def _route_after_deduplicate(state: ScholarState) -> str:
    papers_count = len(state.get("papers", []))
    searched = state.get("searched_queries", [])
    if not papers_count and searched:
        logger.warning(f"[H2 熔断] 搜索 {len(searched)} 个词后论文数为 0, 短路到 no_results")
        return "no_results"
    return "evaluate"


def _decide_after_evaluate(state: ScholarState) -> str:
    papers_count = len(state.get("papers", []))
    gaps = state.get("coverage_gaps", [])
    if papers_count < 10 and gaps:
        done = set(state.get("searched_queries", []))
        pending = [q for q in state.get("search_queries", []) if q not in done]
        if pending:
            global _RE_SEARCH_TRIGGERED
            _RE_SEARCH_TRIGGERED = True
            logger.info(f"[H9 补搜] papers={papers_count}<10, gaps={gaps}")
            return "dispatch_searchers"
    return "curate_sources"


def _route_after_quality_gate(state: ScholarState) -> str:
    attempts = state.get("review_attempts", 0)
    if attempts >= 3:
        logger.warning(f"[H7 硬上限] review_attempts={attempts}>=3, 强制导出")
        return "export"
    if state.get("needs_more_papers", False):
        global _RE_SEARCH_TRIGGERED
        _RE_SEARCH_TRIGGERED = True
        logger.info("[H7 补搜] 审稿人判定 needs_more_papers=true")
        return "dispatch_searchers"
    scores = state.get("review_scores") or {}
    total = sum(scores.values())
    if total >= 10:
        logger.info(f"[H7 达标] total={total}>=10, 导出")
        return "export"
    logger.info(f"[H7 重写] total={total}<10, 重修")
    return "write"


def _no_results_node(state: ScholarState) -> dict:
    """Fuse node: generate a helpful message when no papers found."""
    queries_text = ', '.join(state.get("searched_queries", []))
    content = f"""# 文献综述: {state.get('user_query', '')}

> ❌ **未找到相关论文**

搜索词: {queries_text}

建议:
- 尝试更通用的关键词
- 检查搜索词拼写
- 缩小研究范围
"""
    return {"review_content": content}


# ══════════════════════════════════════════════════════════════════════════════
# Graph builder — standalone replacement for ScholarAgent(BaseAgent)
# ══════════════════════════════════════════════════════════════════════════════

def build_graph(
    model_spec: str | None = None,
    checkpointer=None,
    store=None,
) -> CompiledStateGraph:
    """Build and compile the Papyr literature review StateGraph.

    Args:
        model_spec: 'provider/model' string. Defaults to PAPYR_GENERATE_MODEL env var.
        checkpointer: LangGraph checkpointer (InMemorySaver, SqliteSaver, etc.).
                      If None, uses InMemorySaver from langgraph.
        store: LangGraph Store for cross-session memory. Optional.

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    from langgraph.checkpoint.memory import InMemorySaver

    if model_spec is None:
        model_spec = DEFAULT_GENERATE_MODEL

    model = _load_chat_model(model_spec)
    checkpointer = checkpointer or InMemorySaver()

    builder = StateGraph(ScholarState)

    # Register all 12 nodes
    builder.add_node("analyze", partial(_analyze_node, model=model))
    builder.add_node("search_single", _search_single)
    builder.add_node("deduplicate", _deduplicate_node)
    builder.add_node("no_results", _no_results_node)
    builder.add_node("evaluate", partial(_evaluate_node, model=model))
    builder.add_node("retrieve_knowledge", _retrieve_knowledge_node)
    builder.add_node("curate_sources", _curate_sources_node)
    builder.add_node("extract_keypoints", partial(_extract_keypoints_node, model=model))
    builder.add_node("dispatch_searchers", lambda _: {})
    builder.add_node("outline", partial(_outline_node, model=model))
    builder.add_node("write", partial(_write_node, model=model))
    builder.add_node("verify_citations", _verify_citations_node)
    builder.add_node("check_faithfulness", partial(_check_faithfulness_node, model=model))
    builder.add_node("review", partial(_review_node, model=model))
    builder.add_node("chat_response", partial(_chat_response_node, model=model))
    builder.add_node("export", _export_node)

    # Wire edges
    builder.add_edge(START, "analyze")
    builder.add_conditional_edges(
        "analyze", _route_after_analyze,
        {"dispatch_searchers": "dispatch_searchers", "write": "write",
         "chat_response": "chat_response", END: END},
    )
    builder.add_edge("search_single", "deduplicate")
    builder.add_conditional_edges(
        "deduplicate", _route_after_deduplicate,
        {"no_results": "no_results", "evaluate": "evaluate"},
    )
    builder.add_conditional_edges(
        "evaluate", _decide_after_evaluate,
        {"dispatch_searchers": "dispatch_searchers", "curate_sources": "curate_sources"},
    )
    builder.add_conditional_edges("dispatch_searchers", _route_to_searchers)
    builder.add_edge("curate_sources", "extract_keypoints")
    builder.add_edge("extract_keypoints", "retrieve_knowledge")
    builder.add_edge("retrieve_knowledge", "outline")
    builder.add_edge("outline", "write")
    builder.add_edge("write", "verify_citations")
    builder.add_edge("verify_citations", "check_faithfulness")
    builder.add_edge("check_faithfulness", "review")
    builder.add_edge("chat_response", END)
    builder.add_edge("no_results", "export")
    builder.add_conditional_edges(
        "review", _route_after_quality_gate,
        {"dispatch_searchers": "dispatch_searchers", "write": "write", "export": "export"},
    )
    builder.add_edge("export", END)

    return builder.compile(checkpointer=checkpointer, store=store)
