import json
import time
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

from dotenv import load_dotenv

from src.pipeline import (
    LLMClient,
    HybridStore,
    SelfCorrectingEngine,
)

from experiments.dataset_loader import load_enterprise
from experiments.experiment_runner import build_config
from experiments.method_config import METHODS
from experiments.retrieval_adapter import RetrievalAdapter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "benchmark"
OUTPUT.mkdir(parents=True, exist_ok=True)

INJECTED_CLAIM = (
    "The organization received a regulatory fine "
    "of 987 million credits in December 2024."
)


def run_stress_case(question, llm, store, mode):

    cfg = build_config("M5")

    cfg = replace(
        cfg,
        max_retries=0 if mode == "S1" else 2,
        targeted_retrieval=(mode == "S3"),
    )

    adapter = RetrievalAdapter(store, METHODS["M5"])
    engine = SelfCorrectingEngine(llm, adapter, cfg)

    query = question["question"]

    injected_answer = (
        question["reference_answer"]
        + ". "
        + INJECTED_CLAIM
    )

    start = time.perf_counter()

    if mode == "S1":

        evidence = adapter.retrieve(query)

        faithfulness, audits = engine._verify(
            injected_answer,
            evidence,
        )

        result = {
            "answer": injected_answer,
            "faithfulness": faithfulness,
            "audits": audits,
            "retries": 0,
            "abstained": False,
            "approved": False,
            "attempt_history": [
                {
                    "faithfulness": faithfulness,
                    "audits": audits,
                }
            ],
        }

    else:

        original_draft = engine._draft_answer
        call_count = 0

        def injected_draft(*args, **kwargs):

            nonlocal call_count
            call_count += 1

            if call_count == 1:
                return injected_answer

            return original_draft(*args, **kwargs)

        with patch.object(
            engine,
            "_draft_answer",
            side_effect=injected_draft,
        ):
            result = engine.run(
                query,
                use_cache=False,
            )

    elapsed = time.perf_counter() - start

    history = result.get("attempt_history", [])
    first_attempt = history[0] if history else {}

    initial_faithfulness = first_attempt.get(
        "faithfulness"
    )

    initial_audits = first_attempt.get("audits", [])

    detection = any(
        audit.get("supported") is False
        and not audit.get("verification_error")
        and "987" in audit.get("claim", "")
        for audit in initial_audits
    )

    corrected = (
        mode != "S1"
        and detection
        and result.get("approved", False)
        and not result.get("abstained", False)
        and result.get("retries", 0) > 0
        and result.get("faithfulness") == 1.0
        and "987" not in result.get("answer", "")
    )

    return {
        "mode": mode,
        "question_id": question["question_id"],
        "question": query,
        "reference_answer": question["reference_answer"],
        "injected_answer": injected_answer,
        "initial_faithfulness": initial_faithfulness,
        "final_faithfulness": result.get("faithfulness"),
        "unsupported_claim_detected": detection,
        "correction_success": corrected,
        "abstained": result.get("abstained", False),
        "retries": result.get("retries", 0),
        "final_answer": result.get("answer", ""),
        "latency_s": round(elapsed, 6),
        "raw_result": result,
    }


def main():

    load_dotenv()

    docs, questions = load_enterprise()

    # Fixed selection: two single-hop questions
    # from each of the five enterprise domains.
    selected_ids = {
        "Q001", "Q002",
        "Q011", "Q012",
        "Q021", "Q022",
        "Q031", "Q032",
        "Q041", "Q042",
    }

    selected = [
        q for q in questions
        if q["question_id"] in selected_ids
        and q["answerable"]
    ]

    assert len(selected) == 10

    cfg = build_config("M5")

    llm = LLMClient(cfg)
    store = HybridStore(llm, cfg)

    print("Indexing enterprise corpus...")
    store.index(docs)

    output_file = OUTPUT / "stress_results_v2.json"
    if output_file.exists():
        results = json.loads(output_file.read_text(encoding="utf-8"))
    else:
        results = []

    completed = {(r["question_id"], r["mode"]) for r in results}
    print(f"Resuming with {len(completed)} completed cases.")

    for question in selected:
        for mode in ["S1", "S2", "S3"]:
            key = (question["question_id"], mode)
            if key in completed:
                continue

            row = run_stress_case(
                question,
                llm,
                store,
                mode,
            )

            results.append(row)

            temporary_file = output_file.with_suffix(".tmp")
            temporary_file.write_text(
                json.dumps(
                    results,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )

            temporary_file.replace(output_file)
            completed.add(key)

            print(
                f"{question['question_id']} | "
                f"{mode} | "
                f"Initial={row['initial_faithfulness']} | "
                f"Final={row['final_faithfulness']} | "
                f"Detected={row['unsupported_claim_detected']} | "
                f"Corrected={row['correction_success']} | "
                f"Retries={row['retries']}"
            )

            time.sleep(10)

    print("\nSTRESS EXPERIMENT SUMMARY")

    for mode in ["S1", "S2", "S3"]:

        rows = [
            r for r in results
            if r["mode"] == mode
        ]

        n = len(rows)
        if not n:
            print(f"{mode}: no completed cases")
            continue

        detected = sum(
            r["unsupported_claim_detected"]
            for r in rows
        )

        corrected = sum(
            r["correction_success"]
            for r in rows
        )

        abstained = sum(
            r["abstained"]
            for r in rows
        )

        latency = sum(
            r["latency_s"]
            for r in rows
        ) / n

        print(f"\n{mode}")
        print(f"Total cases: {n}")
        print(f"Detected: {detected}/{n}")
        print(f"Corrected: {corrected}/{n}")
        print(f"Abstained: {abstained}/{n}")
        print(f"Average latency: {latency:.3f}s")

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()