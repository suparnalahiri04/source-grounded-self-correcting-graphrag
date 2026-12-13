
import re
import string
from collections import Counter


def normalize_answer(text):
    text = str(text).casefold()

    # Remove generated source citations
    text = re.sub(r"\[[^\]]*\]", " ", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove English articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # Normalize whitespace
    return " ".join(text.split())


def exact_match(prediction, reference):
    return float(
        normalize_answer(prediction)
        == normalize_answer(reference)
    )


def token_f1(prediction, reference):
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(reference).split()

    if not pred or not gold:
        return float(pred == gold)

    common = Counter(pred) & Counter(gold)
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred)
    recall = overlap / len(gold)

    return 2 * precision * recall / (precision + recall)


if __name__ == "__main__":

    tests = [
        ("Exact answer",
         exact_match("Nexis Logistics", "Nexis Logistics"), 1.0),

        ("Case normalization",
         exact_match("NEXIS LOGISTICS", "Nexis Logistics"), 1.0),

        ("Citation removal",
         exact_match(
             "Nexis Logistics [doc2.pdf, p.2]",
             "Nexis Logistics"
         ), 1.0),

        ("Incorrect answer",
         exact_match("AlphaTech", "Nexis Logistics"), 0.0),

        ("Perfect F1",
         token_f1("Nexis Logistics", "Nexis Logistics"), 1.0),

        ("Zero overlap",
         token_f1("AlphaTech", "Nexis Logistics"), 0.0),

        ("Partial overlap",
         token_f1("Nexis", "Nexis Logistics"), 2 / 3),
    ]

    passed = 0

    for name, actual, expected in tests:
        assert abs(actual - expected) < 1e-9, name
        print(f"{name}: PASS")
        passed += 1

    print(f"\nFINAL RESULT: {passed}/7 tests passed")
