"""Smoke test — verifies graph compiles and basic invoke works.

Requires SILICONFLOW_API_KEY env var.
Run:  python -m tests.test_smoke
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


async def test_graph_compiles():
    """Verify the graph compiles without error."""
    from papyr.graph import build_graph

    graph = build_graph()
    assert graph is not None
    logger.info("✅ Graph compiles successfully")
    return graph


async def test_extract_keypoints():
    """Verify extract_keypoints node works with hardcoded papers."""
    from langchain_openai import ChatOpenAI
    from papyr.graph import _extract_keypoints_node, ScholarState

    api_key = os.getenv("SILICONFLOW_API_KEY", "")
    if not api_key:
        logger.warning("⚠️  SILICONFLOW_API_KEY not set, skipping LLM test")
        return

    model = ChatOpenAI(
        model="deepseek-ai/DeepSeek-V3",
        api_key=api_key,
        base_url="https://api.siliconflow.cn/v1",
        temperature=0,
    )

    # Minimal state with 2 test papers
    state: ScholarState = {
        "messages": [],
        "papers": [
            {
                "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "authors": ["Patrick Lewis", "Ethan Perez"],
                "venue": "NeurIPS 2020",
                "year": "2020",
                "abstract": "We introduce RAG models combining parametric memory with non-parametric memory. "
                           "RAG retrieves documents conditioned on input, then generates output conditioned on both. "
                           "Achieves SOTA on three open-domain QA tasks.",
            },
            {
                "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
                "authors": ["Jason Wei", "Xuezhi Wang"],
                "venue": "NeurIPS 2022",
                "year": "2022",
                "abstract": "Chain-of-thought prompting significantly improves LLMs on complex reasoning. "
                           "PaLM 540B with chain-of-thought achieves 90.1% on GSM8K.",
            },
        ],
        "user_query": "test",
        "search_queries": [],
        "searched_queries": [],
        "raw_papers": [],
        "coverage_gaps": [],
        "outline": None,
        "review_content": None,
        "reviewer_feedback": None,
        "review_attempts": 0,
        "retrieved_knowledge": [],
        "citation_issues": [],
        "review_scores": None,
    }

    result = await _extract_keypoints_node(state, model=model)
    summaries = result.get("paper_summaries", [])
    logger.info(f"Extracted {len(summaries)} paper summaries")
    for s in summaries:
        logger.info(f"  Title: {s.get('title', '')[:60]}")
        logger.info(f"  Core: {s.get('core_contribution', '')[:80]}")
        logger.info(f"  Method: {s.get('method', '')[:80]}")
    assert len(summaries) == 2, f"Expected 2 summaries, got {len(summaries)}"
    logger.info("✅ extract_keypoints works correctly")


async def test_search_tools():
    """Verify search tools return results."""
    from papyr.search_tools import arxiv_search, semantic_scholar_search, openalex_search

    query = "Retrieval-Augmented Generation"

    # Test arXiv
    result = arxiv_search(query)
    papers = result.get("papers", [])
    logger.info(f"arXiv: {len(papers)} papers")
    assert isinstance(papers, list)

    # Test Semantic Scholar
    result = semantic_scholar_search(query, limit=3)
    papers = result.get("papers", [])
    logger.info(f"Semantic Scholar: {len(papers)} papers")
    assert isinstance(papers, list)

    # Test OpenAlex
    result = openalex_search(query, per_page=3)
    papers = result.get("papers", [])
    logger.info(f"OpenAlex: {len(papers)} papers")
    assert isinstance(papers, list)

    logger.info("✅ Search tools work correctly")


async def main():
    logger.info("=" * 60)
    logger.info("Papyr Smoke Tests")
    logger.info("=" * 60)

    await test_graph_compiles()
    await test_search_tools()

    if os.getenv("SILICONFLOW_API_KEY"):
        await test_extract_keypoints()
    else:
        logger.info("⚠️  Skipping LLM tests (no API key)")

    logger.info("\n✅ All smoke tests passed!")


if __name__ == "__main__":
    asyncio.run(main())
