"""Papyr web UI — Streamlit-based interface for literature review generation."""

import asyncio
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def main():
    """Launch the Streamlit web UI."""
    import streamlit as st

    st.set_page_config(
        page_title="Papyr — AI Literature Review",
        page_icon="📜",
        layout="wide",
    )

    # ── Sidebar ──
    with st.sidebar:
        st.title("📜 Papyr")
        st.caption("AI-powered Literature Review Agent")

        st.divider()
        st.markdown("### Model Config")

        model_spec = st.text_input(
            "Generate Model",
            value=os.getenv("PAPYR_GENERATE_MODEL", "siliconflow/Pro/deepseek-ai/DeepSeek-V3"),
            help="provider/model format, e.g. siliconflow/Pro/deepseek-ai/DeepSeek-V3",
        )
        judge_spec = st.text_input(
            "NLI Judge Model",
            value=os.getenv("PAPYR_JUDGE_MODEL", "siliconflow/Pro/moonshotai/Kimi-K2.5"),
            help="Separate model for NLI faithfulness verification",
        )

        st.divider()
        st.markdown("### Pipeline")
        st.markdown("""
        1. 🔍 **Analyze** — intent + search keywords
        2. 🌐 **Search** — arXiv + Semantic Scholar + OpenAlex
        3. 📊 **Curate** — credibility sort, top 15
        4. 🗜️ **Extract** — Map-Reduce keypoints (40k→3k tokens)
        5. 📝 **Outline + Write** — chapter planning + generation
        6. 🔬 **NLI Verify** — dual-judge faithfulness check
        7. ✅ **Review + Export**
        """)

        st.divider()
        st.caption("Tech: LangGraph v1 · DeepSeek-V3 · Kimi-K2.5")

    # ── Main ──
    st.title("📜 Papyr")
    st.caption("Enter a research topic and get a structured literature review with NLI-verified citations.")

    query = st.text_area(
        "Research Topic",
        placeholder="e.g. Retrieval-Augmented Generation for knowledge-intensive NLP tasks",
        height=80,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        run_btn = st.button("🚀 Generate Review", type="primary", use_container_width=True)
    with col2:
        pass

    if not run_btn:
        st.info("Enter a research topic and click **Generate Review** to start.")
        return

    if not query.strip():
        st.warning("Please enter a research topic.")
        return

    # Check API key
    api_key = os.getenv("SILICONFLOW_API_KEY", "")
    if not api_key:
        st.error("SILICONFLOW_API_KEY not set. Please set it in your environment or .env file.")
        return

    # Set judge model env var for graph
    os.environ["PAPYR_JUDGE_MODEL"] = judge_spec

    from papyr.agent import PapyrAgent

    agent = PapyrAgent(model_spec=model_spec)

    # ── Run pipeline with progress ──
    status_container = st.empty()
    progress_bar = st.progress(0)
    log_container = st.empty()

    status_container.info("Initializing pipeline...")
    progress_bar.progress(5)

    # We run the pipeline and capture node-level progress
    thread_id = "papyr_web"

    # Track progress by monitoring the graph stream
    node_names = [
        "analyze", "search_single", "deduplicate", "evaluate",
        "curate_sources", "extract_keypoints", "outline", "write",
        "verify_citations", "check_faithfulness", "review", "export",
    ]
    completed_nodes = []

    try:
        status_container.info("🔍 Analyzing intent...")
        progress_bar.progress(10)

        result = asyncio.run(agent.run(query.strip(), thread_id=thread_id))

        progress_bar.progress(50)
        status_container.info("📝 Generating review...")

        review = result.get("review_content", "")
        faith = result.get("faithfulness_score", 0)
        nli_results = result.get("nli_results", [])
        citation_issues = result.get("citation_issues", [])
        scores = result.get("review_scores", {})

        progress_bar.progress(90)
        status_container.info("🔬 Running NLI verification...")

        progress_bar.progress(100)
        status_container.success("✅ Review complete!")

    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        logger.exception("Pipeline error")
        return

    # ── Results ──
    st.divider()

    # Metrics row
    m1, m2, m3, m4, m5 = st.columns(5)
    entailed = sum(1 for r in nli_results if r["verdict"] == "entailment")
    neutral = sum(1 for r in nli_results if r["verdict"] == "neutral")
    contra = sum(1 for r in nli_results if r["verdict"] == "contradiction")
    nli_total = len(nli_results)

    m1.metric("NLI Faithfulness", f"{faith:.1%}")
    m2.metric("Claims Verified", str(nli_total))
    m3.metric("Entailed", str(entailed) if nli_total else "N/A")
    m4.metric("Contradictions", str(contra), delta=None if contra == 0 else f"-{contra}")
    m5.metric("Citation Issues", str(len(citation_issues)))

    # Review content
    st.markdown("### 📄 Literature Review")
    st.markdown(review)

    # NLI Detail (collapsible)
    if nli_results:
        with st.expander(f"🔬 NLI Verification Detail ({nli_total} claims)", expanded=False):
            st.markdown(f"**Faithfulness Score**: {faith:.1%}")
            st.markdown(f"- Entailment: {entailed}")
            st.markdown(f"- Neutral: {neutral}")
            st.markdown(f"- Contradiction: {contra}")

            if contra > 0:
                st.warning(f"⚠️ {contra} claims contradict their cited sources!")

            # Show per-claim verdicts
            for r in nli_results:
                verdict = r["verdict"]
                emoji = {"entailment": "✅", "neutral": "⬜", "contradiction": "❌"}.get(verdict, "❓")
                st.markdown(
                    f"{emoji} **[{verdict}]** _{r.get('claim', '')[:120]}_  \n"
                    f"   → cited: {r.get('cited_paper_title', '')[:80]}"
                )

    # Citation issues
    if citation_issues:
        with st.expander(f"⚠️ Citation Issues ({len(citation_issues)})", expanded=False):
            for iss in citation_issues:
                st.warning(iss)

    # Scores
    if scores:
        with st.expander("📊 Review Scores", expanded=False):
            for dim, score in scores.items():
                stars = "⭐" * int(score) + "☆" * (5 - int(score))
                st.markdown(f"{dim}: {stars} ({score}/5)")


if __name__ == "__main__":
    main()
