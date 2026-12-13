import csv
import time
from pathlib import Path
from typing import List, Union

import matplotlib.pyplot as plt
import numpy as np

from pipeline import Config, GeminiClient, HybridStore, SelfCorrectingEngine

EVAL_DOCS = [
    {
        "doc_id": "doc1.pdf",
        "page": 1,
        "text": "AlphaTech acquired a 65% controlling stake in Nexis Logistics in 2025 to expand regional freight operations.",
    },
    {
        "doc_id": "doc2.pdf",
        "page": 2,
        "text": "Nexis Logistics operates a primary maritime supply-chain partnership with Vanguard Shipping across Southeast Asian ports.",
    },
    {
        "doc_id": "doc3.pdf",
        "page": 3,
        "text": "Vanguard Shipping was placed on a restricted trade sanctions list due to compliance violations in maritime transit.",
    },
    {
        "doc_id": "doc4.pdf",
        "page": 1,
        "text": "Helvetia AI Lab developed Project Atlas, a temporal knowledge graph system for auditing enterprise contracts.",
    },
    {
        "doc_id": "doc5.pdf",
        "page": 2,
        "text": "Project Atlas uses GraphVerifier to audit generated compliance summaries before executive release.",
    },
    {
        "doc_id": "doc6.pdf",
        "page": 4,
        "text": "GraphVerifier enforces a minimum faithfulness threshold of 0.85 and blocks unverified regulatory claims.",
    },
    {
        "doc_id": "doc7.pdf",
        "page": 1,
        "text": "Kestrel DB is an open-source columnar analytics engine designed for low-latency time-series aggregations.",
    },
    {
        "doc_id": "doc8.pdf",
        "page": 1,
        "text": "Solaris Mesh is a wireless telemetry protocol used in agricultural sensor networks.",
    },
]

EVAL_QA = [
    {
        "qid": "q1",
        "question": "Does AlphaTech have indirect exposure to sanctioned trade entities?",
        "expected_keywords": ["vanguard shipping"],
    },
    {
        "qid": "q2",
        "question": "Which company connects AlphaTech to Vanguard Shipping?",
        "expected_keywords": ["nexis logistics"],
    },
    {
        "qid": "q3",
        "question": "Which verification module is used by the system developed at Helvetia AI Lab?",
        "expected_keywords": ["graphverifier"],
    },
    {
        "qid": "q4",
        "question": "What minimum faithfulness threshold is enforced by the verifier used in Project Atlas?",
        "expected_keywords": ["0.85"],
    },
    {
        "qid": "q5",
        "question": "Was AlphaTech fined $15 million by regulators?",
        "expected_keywords": ["not", "no ", "insufficient", "none", "no evidence", "does not"],
    },
    {
        "qid": "q6",
        "question": "Which company has a supply-chain partnership with Vanguard Shipping?",
        "expected_keywords": ["nexis logistics"],
    },
]


def run_vector_only(llm: GeminiClient, store: HybridStore, engine: SelfCorrectingEngine, question: str) -> dict:
    """Baseline: Standard Vector RAG (top-2 chunks only, no graph, no self-correction)."""
    t0 = time.perf_counter()
    q_vec = llm.embed([question])[0]
    scores = store.embeddings @ q_vec
    top_idx = np.argsort(-scores)[:2]
    vec_chunks = [store.chunks[int(i)] for i in top_idx]

    evidence = {"chunks": vec_chunks, "triplets": []}
    answer = engine._draft_answer(question, evidence)
    latency = time.perf_counter() - t0

    faith, _ = engine._verify(answer, evidence)
    return {
        "answer": answer,
        "faithfulness": faith,
        "latency": round(latency, 3),
        "retries": 0,
    }


def run_graphrag(engine: SelfCorrectingEngine, question: str) -> dict:
    """Proposed: Self-Correcting GraphRAG (Hybrid retrieval + Runtime Verification Gate)."""
    t0 = time.perf_counter()
    out = engine.run(question)
    latency = time.perf_counter() - t0
    return {
        "answer": out["answer"],
        "faithfulness": out["faithfulness"],
        "latency": round(latency, 3),
        "retries": out["retries"],
    }


def keyword_match(answer: str, expected: Union[str, List[str]]) -> float:
    ans_low = answer.lower()
    if isinstance(expected, str):
        return 1.0 if expected.lower() in ans_low else 0.0
    return 1.0 if any(k.lower() in ans_low for k in expected) else 0.0


def save_chart(summary_rows: List[dict], out_path: Path) -> None:
    modes = [r["mode"] for r in summary_rows]
    acc = [r["accuracy_pct"] for r in summary_rows]
    faith = [r["faithfulness_pct"] for r in summary_rows]

    x = np.arange(len(modes))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - width / 2, acc, width, label="Multi-Hop Accuracy (%)", color="#2563EB")
    b2 = ax.bar(x + width / 2, faith, width, label="Faithfulness Score (%)", color="#10B981")

    ax.set_ylabel("Score (%)")
    ax.set_title("Standard Vector RAG vs. Self-Correcting GraphRAG")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, 115)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    cfg = Config()
    llm = GeminiClient(cfg)
    store = HybridStore(llm, cfg)
    store.index(EVAL_DOCS)
    engine = SelfCorrectingEngine(llm, store, cfg)

    results = {"Standard Vector RAG": [], "Self-Correcting GraphRAG": []}

    print(f"Indexed {len(store.chunks)} docs and {len(store.triplets)} triplets. Starting evaluation...\n")

    for item in EVAL_QA:
        q = item["question"]
        kws = item["expected_keywords"]

        v_res = run_vector_only(llm, store, engine, q)
        v_res["match"] = keyword_match(v_res["answer"], kws)
        results["Standard Vector RAG"].append(v_res)

        g_res = run_graphrag(engine, q)
        g_res["match"] = keyword_match(g_res["answer"], kws)
        results["Self-Correcting GraphRAG"].append(g_res)

        print(f"[{item['qid']}] {q}")
        print(f"  Vector RAG -> Match: {v_res['match']} | Faith: {v_res['faithfulness']} | {v_res['latency']}s")
        print(f"  GraphRAG   -> Match: {g_res['match']} | Faith: {g_res['faithfulness']} | {g_res['latency']}s | Retries: {g_res['retries']}\n")

    summary_rows = []
    for mode, rows in results.items():
        n = len(rows)
        acc_pct = round(100.0 * sum(r["match"] for r in rows) / n, 2)
        faith_pct = round(100.0 * sum(r["faithfulness"] for r in rows) / n, 2)
        halluc_pct = round(100.0 * sum(1 for r in rows if r["faithfulness"] < cfg.faithfulness_threshold) / n, 2)
        avg_lat = round(sum(r["latency"] for r in rows) / n, 3)
        summary_rows.append(
            {
                "mode": mode,
                "queries": n,
                "accuracy_pct": acc_pct,
                "faithfulness_pct": faith_pct,
                "hallucination_pct": halluc_pct,
                "avg_latency_s": avg_lat,
            }
        )

    out_csv = Path("outputs/eval_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    out_png = Path("outputs/comparison_chart.png")
    save_chart(summary_rows, out_png)

    print("=== FINAL SUMMARY ===")
    for r in summary_rows:
        print(r)
    print(f"\nSaved CSV to {out_csv} and chart to {out_png}")


if __name__ == "__main__":
    main()