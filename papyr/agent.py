"""PapyrAgent — minimal harness for the literature review pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from pathlib import Path
from typing import AsyncIterator

from dotenv import load_dotenv

from .graph import DEFAULT_GENERATE_MODEL, build_graph

load_dotenv()
logger = logging.getLogger(__name__)


class PapyrAgent:
    """Standalone literature review agent.

    Usage:
        agent = PapyrAgent(model_spec="siliconflow/Pro/deepseek-ai/DeepSeek-V3")
        result = await agent.run("Write a review on RAG for knowledge-intensive NLP")
        print(result["review_content"])
    """

    def __init__(
        self,
        model_spec: str | None = None,
        output_dir: str | Path | None = None,
    ):
        self.model_spec = model_spec or DEFAULT_GENERATE_MODEL
        if output_dir:
            import papyr.graph as g
            g.OUTPUT_DIR = Path(output_dir)

        self._graph = build_graph(model_spec=self.model_spec)

    async def run(self, query: str, thread_id: str | None = None) -> dict:
        """Run the full pipeline and return the final state.

        Returns a dict with keys: review_content, faithfulness_score,
        nli_results, citation_issues, review_scores, etc.
        """
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        final_state = None
        async for event in self._graph.astream(
            {"user_query": query, "messages": []},
            config,
            stream_mode="values",
        ):
            final_state = event

        if final_state is None:
            return {"review_content": "", "error": "Pipeline produced no output"}

        return {
            "review_content": final_state.get("review_content", ""),
            "faithfulness_score": final_state.get("faithfulness_score", 0.0),
            "nli_results": final_state.get("nli_results", []),
            "citation_issues": final_state.get("citation_issues", []),
            "review_scores": final_state.get("review_scores", {}),
            "papers": final_state.get("papers", []),
            "paper_summaries": final_state.get("paper_summaries", []),
            "intent": final_state.get("intent", "new"),
        }

    async def stream(self, query: str, thread_id: str | None = None) -> AsyncIterator[dict]:
        """Stream the pipeline, yielding intermediate states."""
        thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        async for event in self._graph.astream(
            {"user_query": query, "messages": []},
            config,
            stream_mode="updates",
        ):
            yield event

    def run_sync(self, query: str, thread_id: str | None = None) -> dict:
        """Synchronous wrapper for run()."""
        return asyncio.run(self.run(query, thread_id))


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    """CLI entry point: papyr <query>"""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Papyr — AI-powered literature review agent",
    )
    parser.add_argument(
        "query", nargs="*",
        help="Research topic or query for literature review",
    )
    parser.add_argument(
        "--model", "-m", type=str, default=None,
        help="Model spec: provider/model (default: from PAPYR_GENERATE_MODEL env)",
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output directory for generated reviews",
    )
    parser.add_argument(
        "--json", "-j", action="store_true",
        help="Output result as JSON (includes faithfulness score, NLI results)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.query:
        parser.print_help()
        sys.exit(1)

    query = " ".join(args.query)
    agent = PapyrAgent(model_spec=args.model, output_dir=args.output)

    print(f"\n🔬 Papyr — Researching: {query[:80]}...\n")
    result = asyncio.run(agent.run(query))

    review = result.get("review_content", "")
    if not review:
        print("❌ Pipeline produced no output.")
        sys.exit(1)

    if args.json:
        # Print structured summary
        summary = {
            k: v for k, v in result.items()
            if k not in ("review_content", "paper_summaries", "nli_results")
        }
        summary["review_content_length"] = len(review)
        summary["nli_entailed"] = sum(
            1 for r in result.get("nli_results", []) if r["verdict"] == "entailment"
        )
        summary["nli_neutral"] = sum(
            1 for r in result.get("nli_results", []) if r["verdict"] == "neutral"
        )
        summary["nli_contradiction"] = sum(
            1 for r in result.get("nli_results", []) if r["verdict"] == "contradiction"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(review)

    faith = result.get("faithfulness_score", 0)
    nli_total = len(result.get("nli_results", []))
    if nli_total:
        entailed = sum(1 for r in result["nli_results"] if r["verdict"] == "entailment")
        contra = sum(1 for r in result["nli_results"] if r["verdict"] == "contradiction")
        print(f"\n---\n📊 NLI Faithfulness: {faith:.1%} ({entailed}/{nli_total} entailed, {contra} contradiction)")


if __name__ == "__main__":
    main()
