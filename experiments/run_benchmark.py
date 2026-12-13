
import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from src.pipeline import Config, LLMClient, HybridStore

from experiments.dataset_loader import (
    load_enterprise,
    load_public
)

from experiments.method_config import METHODS, MODEL
from experiments.experiment_runner import run_method
from experiments.metrics import exact_match, token_f1
from experiments.evidence_metrics import (
    claim_metrics,
    retrieval_metrics
)
from experiments.behavior_metrics import (
    abstention_metrics,
    correction_metrics
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "benchmark"
OUTPUT.mkdir(parents=True, exist_ok=True)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def load_results(path):
    if path.exists():
        return json.loads(
            path.read_text(encoding="utf-8")
        )
    return []


def average(values):
    valid = [v for v in values if v is not None]
    return round(mean(valid), 6) if valid else None


def score_result(question, result):

    answer = result["answer"]
    reference = question["reference_answer"]
    abstained = result.get("abstained", False)

    if not question["answerable"]:
        em = float(abstained)
        f1 = float(abstained)
    elif abstained:
        em = 0.0
        f1 = 0.0
    else:
        em = exact_match(answer, reference)
        f1 = token_f1(answer, reference)

    claims = claim_metrics(
        result.get("audits", [])
    )

    retrieval = retrieval_metrics(
        result.get(
            "evidence",
            {"chunks": [], "triplets": []}
        ),
        question.get("evidence", [])
    )

    return {
        "question_id": question["question_id"],
        "category": question["category"],
        "domain": question.get("domain", "public"),
        "question": question["question"],
        "reference_answer": reference,
        "answerable": question["answerable"],
        "method_id": result["method_id"],
        "method_name": result["method_name"],
        "model": result["model"],
        "answer": answer,
        "exact_match": em,
        "token_f1": f1,
        "approved": result.get("approved", False),
        "abstained": abstained,
        "retries": result.get("retries", 0),
        "latency_s": result["latency_s"],
        **claims,
        **retrieval,
        "raw_result": result
    }


def save_csv(path, rows):

    if not rows:
        return

    flat_rows = [
        {
            k: v for k, v in row.items()
            if k != "raw_result"
        }
        for row in rows
    ]

    fields = list(dict.fromkeys(
        key for row in flat_rows for key in row
    ))

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(flat_rows)


def summarize(results):

    summaries = []

    for method_id, method in METHODS.items():

        rows = [
            r for r in results
            if r["method_id"] == method_id
        ]

        if not rows:
            continue

        summary = {
            "method_id": method_id,
            "method_name": method.name,
            "questions": len(rows),
            "exact_match": average([
                r["exact_match"] for r in rows
            ]),
            "token_f1": average([
                r["token_f1"] for r in rows
            ]),
            "faithfulness": average([
                r["faithfulness"] for r in rows
            ]),
            "unsupported_claim_rate": average([
                r["unsupported_claim_rate"]
                for r in rows
            ]),
            "faithfulness_scored": sum(
                r["faithfulness"] is not None
                for r in rows
            ),
            "retrieval_recall": average([
                r["retrieval_recall"] for r in rows
            ]),
            "retrieval_precision": average([
                r["retrieval_precision"] for r in rows
            ]),
            "average_latency_s": average([
                r["latency_s"] for r in rows
            ]),
            **abstention_metrics(rows),
            **correction_metrics(rows)
        }

        summaries.append(summary)

    return summaries


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["enterprise", "public"],
        default="enterprise"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS)
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.0
    )

    args = parser.parse_args()

    load_dotenv()

    if args.dataset == "enterprise":
        docs, questions = load_enterprise()
    else:
        docs, questions = load_public()

    if args.limit > 0:
        questions = questions[:args.limit]

    label = args.dataset

    if args.limit > 0:
        label += f"_pilot_{args.limit}"

    result_path = OUTPUT / f"{label}_results.json"
    csv_path = OUTPUT / f"{label}_results.csv"
    summary_path = OUTPUT / f"{label}_summary.csv"

    results = load_results(result_path)

    completed = {
        (r["question_id"], r["method_id"])
        for r in results
    }

    print("=" * 60)
    print("GRAPHRAG BENCHMARK")
    print("=" * 60)
    print("Dataset:", args.dataset)
    print("Documents:", len(docs))
    print("Questions:", len(questions))
    print("Methods:", args.methods)
    print("Model:", MODEL)
    print("Previously completed:", len(completed))

    cfg = Config(
        llm_models=[MODEL],
        top_k_chunks=3,
        max_hops=2,
        max_graph_triplets=12
    )

    llm = LLMClient(cfg)
    store = HybridStore(llm, cfg)

    print("\nIndexing corpus...")
    start = time.perf_counter()

    store.index(docs)

    print(
        "Indexing completed in",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    total = len(questions) * len(args.methods)
    progress = 0

    for question in questions:

        for method_id in args.methods:

            progress += 1

            key = (
                question["question_id"],
                method_id
            )

            if key in completed:
                print(
                    f"[{progress}/{total}] "
                    f"{key} - SKIPPED"
                )
                continue

            print(
                f"\n[{progress}/{total}] "
                f"{question['question_id']} | "
                f"{method_id}",
                flush=True
            )

            try:

                result = run_method(
                    method_id,
                    question["question"],
                    llm,
                    store
                )

                scored = score_result(
                    question,
                    result
                )

                results.append(scored)

                save_json(result_path, results)
                completed.add(key)

                save_csv(csv_path, results)

                save_csv(
                    summary_path,
                    summarize(results)
                )

                print(
                    f"EM={scored['exact_match']:.2f} | "
                    f"F1={scored['token_f1']:.2f} | "
                    f"Faithfulness={scored['faithfulness']} | "
                    f"Retries={scored['retries']} | "
                    f"Latency={scored['latency_s']:.2f}s"
                )

                time.sleep(args.delay)

            except KeyboardInterrupt:

                print("\nStopped by user.")
                print("Completed results are saved.")
                return

            except Exception as error:

                print(
                    f"\nERROR: {type(error).__name__}: "
                    f"{error}"
                )

                print("Completed results are saved.")
                print("Resolve the error and rerun.")
                return

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)

    for summary in summarize(results):
        print(json.dumps(summary, indent=2))

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()
