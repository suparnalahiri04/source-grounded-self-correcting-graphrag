
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "benchmark"


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_enterprise():
    documents = read_json(
        BASE / "corpus" / "enterprise_corpus.json"
    )

    questions = read_json(
        BASE / "questions" / "enterprise_questions.json"
    )

    return documents, questions


def load_public():
    corpus = read_json(BASE / "public" / "corpus.json")
    sample = read_json(BASE / "public" / "sample_100.json")

    documents = [
        {
            "doc_id": article["url"],
            "page": 1,
            "text": article["title"] + "\n" + article["body"]
        }
        for article in corpus
    ]

    questions = [
        {
            "question_id": f"public_{q['original_index']}",
            "question": q["query"],
            "reference_answer": q["answer"],
            "category": q["question_type"],
            "answerable": q["question_type"] != "null_query",
            "evidence": [
                {
                    "doc_id": e["url"],
                    "page": 1,
                    "text": e["fact"]
                }
                for e in q["evidence_list"]
            ]
        }
        for q in sample
    ]

    return documents, questions


if __name__ == "__main__":
    enterprise_docs, enterprise_questions = load_enterprise()
    public_docs, public_questions = load_public()

    assert len(enterprise_docs) == 30
    assert len(enterprise_questions) == 50
    assert len(public_docs) == 609
    assert len(public_questions) == 100

    print("Enterprise documents:", len(enterprise_docs))
    print("Enterprise questions:", len(enterprise_questions))
    print("Public documents:", len(public_docs))
    print("Public questions:", len(public_questions))

    print("Total questions:",
          len(enterprise_questions) + len(public_questions))

    print("DATASET LOADER TEST PASSED")
