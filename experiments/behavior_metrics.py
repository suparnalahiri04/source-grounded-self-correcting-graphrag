
def abstention_metrics(results):

    tp = fp = fn = tn = 0

    for result in results:

        expected = not result["answerable"]
        actual = result["abstained"]

        if expected and actual:
            tp += 1
        elif not expected and actual:
            fp += 1
        elif expected and not actual:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None

    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    total = len(results)

    return {
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
        "answer_coverage": (tn + fn) / total if total else None,
        "correct_abstentions": tp,
        "incorrect_abstentions": fp,
        "missed_abstentions": fn,
        "answered_answerable": tn
    }


def correction_metrics(results):

    attempted = [
        r for r in results
        if r.get("retries", 0) > 0
    ]

    successful = [
        r for r in attempted
        if r.get("approved") is True
        and not r.get("abstained", False)
    ]

    return {
        "correction_attempts": len(attempted),
        "successful_corrections": len(successful),
        "correction_success_rate": (
            len(successful) / len(attempted)
            if attempted else None
        ),
        "average_retries": (
            sum(r.get("retries", 0) for r in results)
            / len(results)
            if results else None
        )
    }


if __name__ == "__main__":

    results = [
        {"answerable": False, "abstained": True},
        {"answerable": False, "abstained": True},
        {"answerable": False, "abstained": False},
        {"answerable": True, "abstained": True},
        {"answerable": True, "abstained": False}
    ]

    scores = abstention_metrics(results)

    assert abs(scores["abstention_precision"] - 2/3) < 1e-9
    print("Abstention precision: PASS")

    assert abs(scores["abstention_recall"] - 2/3) < 1e-9
    print("Abstention recall: PASS")

    assert abs(scores["abstention_f1"] - 2/3) < 1e-9
    print("Abstention F1: PASS")

    assert scores["answer_coverage"] == 0.4
    print("Answer coverage: PASS")

    corrections = [
        {"retries": 1, "approved": True, "abstained": False},
        {"retries": 2, "approved": False, "abstained": True},
        {"retries": 0, "approved": True, "abstained": False}
    ]

    scores = correction_metrics(corrections)

    assert scores["correction_attempts"] == 2
    print("Correction attempts: PASS")

    assert scores["correction_success_rate"] == 0.5
    print("Correction success rate: PASS")

    assert scores["average_retries"] == 1.0
    print("Average retries: PASS")

    assert correction_metrics([])["correction_success_rate"] is None
    print("Empty correction handling: PASS")

    print("\nFINAL RESULT: 8/8 tests passed")
