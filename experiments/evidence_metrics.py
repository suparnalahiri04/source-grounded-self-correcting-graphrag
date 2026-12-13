
def claim_metrics(audits):
    if not audits or any(
        a.get("verification_error") for a in audits
    ):
        return {
            "faithfulness": None,
            "unsupported_claim_rate": None,
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0
        }

    total = len(audits)
    supported = sum(
        a.get("supported") is True for a in audits
    )
    unsupported = total - supported

    return {
        "faithfulness": supported / total,
        "unsupported_claim_rate": unsupported / total,
        "total_claims": total,
        "supported_claims": supported,
        "unsupported_claims": unsupported
    }


def retrieval_metrics(retrieved, reference):

    retrieved_sources = {
        (c["doc_id"], c["page"])
        for c in retrieved.get("chunks", [])
    }

    retrieved_sources.update(
        (t["source"], t["page"])
        for t in retrieved.get("triplets", [])
    )

    gold_sources = {
        (e["doc_id"], e["page"])
        for e in reference
    }

    matched = len(retrieved_sources & gold_sources)

    recall = (
        matched / len(gold_sources)
        if gold_sources else None
    )

    precision = (
        matched / len(retrieved_sources)
        if retrieved_sources and gold_sources
        else (0.0 if gold_sources else None)
    )

    return {
        "retrieval_recall": recall,
        "retrieval_precision": precision,
        "retrieved_sources": len(retrieved_sources),
        "required_sources": len(gold_sources),
        "matched_sources": matched
    }


if __name__ == "__main__":

    audits = [
        {"supported": True},
        {"supported": True},
        {"supported": False},
        {"supported": True}
    ]

    scores = claim_metrics(audits)

    assert scores["faithfulness"] == 0.75
    print("Faithfulness: PASS")

    assert scores["unsupported_claim_rate"] == 0.25
    print("Unsupported claim rate: PASS")

    assert claim_metrics([])["faithfulness"] is None
    print("Empty claims handling: PASS")

    assert claim_metrics([
        {"supported": False, "verification_error": "Invalid JSON"}
    ])["faithfulness"] is None
    print("Verification failure handling: PASS")

    retrieved = {
        "chunks": [
            {"doc_id": "doc1", "page": 1},
            {"doc_id": "doc2", "page": 1}
        ],
        "triplets": [
            {"source": "doc3", "page": 1}
        ]
    }

    reference = [
        {"doc_id": "doc1", "page": 1},
        {"doc_id": "doc3", "page": 1}
    ]

    scores = retrieval_metrics(retrieved, reference)

    assert scores["retrieval_recall"] == 1.0
    print("Retrieval recall: PASS")

    assert abs(
        scores["retrieval_precision"] - 2 / 3
    ) < 1e-9
    print("Retrieval precision: PASS")

    assert retrieval_metrics(
        retrieved, []
    )["retrieval_recall"] is None
    print("Unanswerable evidence handling: PASS")

    print("\nFINAL RESULT: 7/7 tests passed")
