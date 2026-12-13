
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch

from experiments.experiment_runner import run_method
from experiments.method_config import METHODS


class MockLLM:

    def embed(self, texts):
        return np.array([[1.0, 0.0]])


class MockStore:

    def __init__(self):
        self.llm = MockLLM()
        self.cfg = SimpleNamespace(top_k_chunks=3)
        self.index_revision = 1

        self.embeddings = np.array([[1.0, 0.0]])

        self.chunks = [
            {
                "doc_id": "test.txt",
                "page": 1,
                "text": "Company A acquired Company B."
            }
        ]

    def _bm25_scores(self, question):
        return np.array([1.0])

    def _graph_retrieve(self, question):
        return [
            {
                "subject": "Company A",
                "relation": "acquired",
                "object": "Company B",
                "source": "test.txt",
                "page": 1,
                "evidence": "Company A acquired Company B."
            }
        ]


def mock_draft(self, question, evidence, feedback=""):
    return "Company A acquired Company B."


def mock_verify(self, answer, evidence):
    return 1.0, [
        {
            "claim": answer,
            "supported": True,
            "score": 1.0
        }
    ]


passed = 0

with patch(
    "src.pipeline.SelfCorrectingEngine._draft_answer",
    mock_draft
), patch(
    "src.pipeline.SelfCorrectingEngine._verify",
    mock_verify
):

    for method_id, method in METHODS.items():

        result = run_method(
            method_id,
            "Which company acquired Company B?",
            MockLLM(),
            MockStore()
        )

        assert result["method_id"] == method_id
        assert result["faithfulness"] == 1.0
        assert result["approved"] is True
        assert result["retries"] == 0
        assert result["cached"] is False
        assert result["latency_s"] >= 0

        assert (
            bool(result["evidence"]["triplets"])
            == method.use_graph
        )

        print(f"{method_id}: {method.name} - PASS")
        passed += 1

print(f"\nFINAL RESULT: {passed}/5 tests passed")
