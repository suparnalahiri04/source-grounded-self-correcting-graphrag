
import time
from dataclasses import replace

from src.pipeline import Config, SelfCorrectingEngine
from experiments.retrieval_adapter import RetrievalAdapter

from experiments.method_config import (
    METHODS,
    MODEL,
    TOP_K_CHUNKS,
    MAX_HOPS,
    MAX_GRAPH_TRIPLETS,
    MAX_RETRIES,
    FAITHFULNESS_THRESHOLD,
    STRICT_VERIFICATION,
)


def build_config(method_id):
    method = METHODS[method_id]

    return Config(
        llm_models=[MODEL],
        top_k_chunks=TOP_K_CHUNKS,
        max_hops=MAX_HOPS,
        max_graph_triplets=MAX_GRAPH_TRIPLETS,
        max_retries=MAX_RETRIES if method.self_correction else 0,
        faithfulness_threshold=FAITHFULNESS_THRESHOLD,
        strict_verification=STRICT_VERIFICATION,
        targeted_retrieval=method.targeted_retrieval,
    )


def run_method(method_id, question, llm, store):

    method = METHODS[method_id]
    cfg = build_config(method_id)

    adapter = RetrievalAdapter(store, method)

    engine = SelfCorrectingEngine(
        llm=llm,
        store=adapter,
        cfg=cfg
    )

    start = time.perf_counter()

    if method.self_correction:
        result = engine.run(
            question,
            use_cache=False
        )

    else:
        evidence = adapter.retrieve(question)

        answer = engine._draft_answer(
            question,
            evidence
        )

        abstained = (
            answer.strip().rstrip(".").casefold()
            == "insufficient verified evidence to answer"
        )

        if abstained:
            faithfulness = None
            audits = []
            approved = False
        else:
            faithfulness, audits = engine._verify(
                answer,
                evidence
            )

            approved = (
                faithfulness == 1.0
                and bool(audits)
                and not any(
                    a.get("verification_error")
                    for a in audits
                )
            )

        result = {
            "question": question,
            "answer": answer,
            "faithfulness": faithfulness,
            "approved": approved,
            "abstained": abstained,
            "retries": 0,
            "audits": audits,
            "evidence": evidence,
            "cached": False,
        }

    result["latency_s"] = round(
        time.perf_counter() - start, 6
    )

    result["method_id"] = method_id
    result["method_name"] = method.name
    result["model"] = MODEL

    return result


if __name__ == "__main__":

    for method_id, method in METHODS.items():

        cfg = build_config(method_id)

        assert cfg.llm_models == [MODEL]
        assert cfg.top_k_chunks == TOP_K_CHUNKS
        assert cfg.targeted_retrieval == method.targeted_retrieval

        expected_retries = (
            MAX_RETRIES if method.self_correction else 0
        )

        assert cfg.max_retries == expected_retries

        print(
            f"{method_id}: {method.name} | "
            f"Retries={cfg.max_retries} | "
            f"Targeted={cfg.targeted_retrieval} - PASS"
        )

    print("\nFINAL RESULT: 5/5 configuration tests passed")
