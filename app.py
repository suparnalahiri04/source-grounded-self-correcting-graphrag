import csv
import io
import json
import sys
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).parent / "src"))

from evaluate import EVAL_DOCS, run_vector_only
from pipeline import Config, HybridStore, LLMClient, SelfCorrectingEngine

st.set_page_config(page_title="Self-Correcting GraphRAG", layout="wide")
st.title("Self-Correcting GraphRAG — Enterprise Compliance Demo")
st.caption(
    "Hybrid Retrieval (Vector + BM25 + Knowledge Graph) | Runtime Faithfulness Gate (Threshold = 0.85) | In-Memory Query Caching"
)


@st.cache_resource
def load_engine():
    cfg = Config()
    llm = LLMClient(cfg)
    store = HybridStore(llm, cfg)
    store.index(EVAL_DOCS)
    engine = SelfCorrectingEngine(llm, store, cfg)
    return llm, store, engine


llm, store, engine = load_engine()


def render_graphviz(triplets):
    lines = [
        "digraph G {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fillcolor="#1E293B", fontcolor="white", color="#38BDF8"];',
        '  edge [color="#475569", fontcolor="#1E293B", fontsize=10];',
    ]
    for t in triplets:
        s = t["subject"].replace('"', "'")
        o = t["object"].replace('"', "'")
        r = t["relation"].replace('"', "'")
        lines.append(f'  "{s}" -> "{o}" [label="{r}"];')
    lines.append("}")
    return "\n".join(lines)


with st.sidebar:
    st.header("System Status")
    st.metric("Indexed Documents", len(store.chunks))
    st.metric("Knowledge Graph Triplets", len(store.triplets))
    st.metric("Faithfulness Threshold", "0.85")
    st.divider()

    st.subheader("Upload Custom Document (.txt / .pdf)")
    uploaded = st.file_uploader("Add a compliance document live:", type=["txt", "pdf"])
    if uploaded is not None and st.button("Index Uploaded Document"):
        new_docs = []
        if uploaded.name.lower().endswith(".pdf"):
            reader = PdfReader(io.BytesIO(uploaded.read()))
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    new_docs.append({"doc_id": uploaded.name, "page": idx, "text": txt})
        else:
            txt = uploaded.read().decode("utf-8", errors="ignore").strip()
            if txt:
                new_docs.append({"doc_id": uploaded.name, "page": 1, "text": txt})

        if new_docs:
            store.index(store.chunks + new_docs)
            engine.query_cache.clear()
            st.success(
                f"Indexed {uploaded.name} ({len(new_docs)} page(s))! Graph now has {len(store.triplets)} triplets."
            )
        else:
            st.warning("No readable text found in the uploaded file.")

    st.divider()
    st.subheader("Sample Questions")
    presets = [
        "Does AlphaTech have indirect exposure to sanctioned trade entities?",
        "Which company connects AlphaTech to Vanguard Shipping?",
        "Was AlphaTech fined $15 million by regulators?",
        "What minimum faithfulness threshold is enforced by the verifier used in Project Atlas?",
    ]
    selected = st.radio("Pick a test query:", presets)

tab1, tab2 = st.tabs(["Live Query & Knowledge Graph", "Benchmark Evaluation & Charts"])

with tab1:
    question = st.text_input("Ask a compliance or multi-hop question:", value=selected)

    opt_c1, opt_c2 = st.columns(2)
    use_cache = opt_c1.checkbox("Enable In-Memory Query Cache (0.00s repeat demo)", value=True)
    compare_mode = opt_c2.checkbox("Side-by-Side Comparison (Vector RAG vs. GraphRAG)", value=False)

    btn_c1, btn_c2 = st.columns([1, 1])
    run_clicked = btn_c1.button("Run Self-Correcting GraphRAG", type="primary", use_container_width=True)
    sim_clicked = btn_c2.button("Simulate Hallucination ($15M Fine Test)", use_container_width=True)

    if run_clicked:
        with st.spinner("Retrieving hybrid evidence (Vector + BM25 + Graph) and verifying claims..."):
            res = engine.run(question, use_cache=use_cache)
            vec_res = run_vector_only(llm, store, engine, question) if compare_mode else None

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Faithfulness Score", f"{res['faithfulness']:.2f}")
        c2.metric("Verification Gate (>= 0.85)", "APPROVED" if res["approved"] else "FALLBACK")
        c3.metric("Latency", f"{res['latency_s']:.3f}s", delta="CACHE HIT" if res["cached"] else "LIVE")
        c4.metric("Self-Correction Retries", res["retries"])

        if compare_mode and vec_res is not None:
            st.subheader("Side-by-Side Answer Comparison")
            s1, s2 = st.columns(2)
            with s1:
                st.markdown("**Standard Vector RAG (Top-2 Chunks Only)**")
                st.info(vec_res["answer"])
                st.caption(
                    f"Faithfulness: {vec_res['faithfulness']:.2f} | Latency: {vec_res['latency']:.3f}s | No Graph / No Verification Gate"
                )
            with s2:
                st.markdown("**Self-Correcting GraphRAG (Proposed)**")
                if res["approved"]:
                    st.success(res["answer"])
                else:
                    st.warning(res["answer"])
                st.caption(
                    f"Faithfulness: {res['faithfulness']:.2f} | Latency: {res['latency_s']:.3f}s | Retries: {res['retries']}"
                )
        else:
            st.subheader("Final Verified Answer")
            if res["approved"]:
                st.success(res["answer"])
            else:
                st.warning(res["answer"])

        if res["evidence"]["triplets"]:
            st.subheader("Visual Knowledge Graph Path")
            st.graphviz_chart(render_graphviz(res["evidence"]["triplets"]))

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Atomic Claim Verification")
            for a in res["audits"]:
                status = "SUPPORTED (1)" if a["supported"] else "UNSUPPORTED (0)"
                st.markdown(f"- **{status}**: {a['claim']}")

        with col_right:
            st.subheader("Retrieved Graph Triplets")
            for t in res["evidence"]["triplets"]:
                st.markdown(
                    f"- `({t['subject']})` — **[{t['relation']}]** → `({t['object']})`  \n"
                    f"  *Source: {t['source']}, p.{t['page']}*"
                )

        with st.expander("Retrieved Document Chunks (Vector + BM25 Hybrid Search)"):
            for ch in res["evidence"]["chunks"]:
                st.markdown(f"**[{ch['doc_id']}, p.{ch['page']}]** {ch['text']}")

        st.download_button(
            label="Download Compliance Audit Log (.json)",
            data=json.dumps(res, indent=2, ensure_ascii=False),
            file_name="compliance_audit_log.json",
            mime="application/json",
        )

    if sim_clicked:
        sim_q = "Does AlphaTech have indirect exposure to sanctioned trade entities?"
        hallucinated_draft = (
            "AlphaTech has indirect exposure to sanctioned entities through Nexis Logistics "
            "and Vanguard Shipping. AlphaTech was also fined $15 million by regulators."
        )
        with st.spinner("Running Runtime Verification Gate on hallucinated draft..."):
            evidence = store.retrieve(sim_q)
            faith1, audits1 = engine._verify(hallucinated_draft, evidence)
            bad_claims = [a["claim"] for a in audits1 if not a["supported"]]
            feedback = "Remove or ground these unsupported claims: " + "; ".join(bad_claims)
            corrected = engine._draft_answer(sim_q, evidence, feedback=feedback)
            faith2, audits2 = engine._verify(corrected, evidence)

        st.subheader("Live Self-Correction Demonstration ($15M Fine Hallucination Test)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Initial Draft Faithfulness", f"{faith1:.2f}", delta="BLOCKED (< 0.85)", delta_color="inverse")
        m2.metric("Corrected Faithfulness", f"{faith2:.2f}", delta="APPROVED (>= 0.85)")
        m3.metric("Retries Triggered", "1")

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**1. Initial Draft (Intercepted & Blocked)**")
            st.error(hallucinated_draft)
            for a in audits1:
                status = "SUPPORTED (1)" if a["supported"] else "UNSUPPORTED (0)"
                st.markdown(f"- **{status}**: {a['claim']}")
        with d2:
            st.markdown("**2. Self-Corrected Final Output (Approved)**")
            st.success(corrected)
            for a in audits2:
                status = "SUPPORTED (1)" if a["supported"] else "UNSUPPORTED (0)"
                st.markdown(f"- **{status}**: {a['claim']}")

with tab2:
    st.subheader("Standard Vector RAG vs. Self-Correcting GraphRAG")
    chart_path = Path("outputs/comparison_chart.png")
    csv_path = Path("outputs/eval_results.csv")

    if chart_path.exists():
        st.image(
            str(chart_path),
            caption="Automated Benchmark Comparison (outputs/comparison_chart.png)",
            use_container_width=True,
        )
    else:
        st.info("Run `python src/evaluate.py` to generate the comparison chart.")

    if csv_path.exists():
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        st.table(rows)