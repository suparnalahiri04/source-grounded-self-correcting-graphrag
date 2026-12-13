
import numpy as np


class RetrievalAdapter:

    def __init__(self, store, method):
        self.store = store
        self.method = method

    def __getattr__(self, name):
        return getattr(self.store, name)

    def retrieve(self, question: str) -> dict:

        q_vec = self.store.llm.embed([question])[0]
        vec_scores = self.store.embeddings @ q_vec

        # M1: Vector-only retrieval
        if self.method.retrieval == "vector":
            scores = vec_scores

        # M2-M5: Hybrid retrieval
        elif self.method.retrieval == "hybrid":
            bm25_scores = self.store._bm25_scores(question)
            scores = 0.6 * vec_scores + 0.4 * bm25_scores

        else:
            raise ValueError(
                f"Unknown retrieval method: {self.method.retrieval}"
            )

        top_idx = np.argsort(
            -scores, kind="stable"
        )[:self.store.cfg.top_k_chunks]

        chunks = [
            self.store.chunks[int(i)]
            for i in top_idx
        ]

        # Enable graph only for M3 and M5
        if self.method.use_graph:
            triplets = self.store._graph_retrieve(question)
        else:
            triplets = []

        return {
            "chunks": chunks,
            "triplets": triplets
        }


if __name__ == "__main__":

    from types import SimpleNamespace
    from method_config import METHODS

    class MockLLM:
        def embed(self, texts):
            return np.array([[1.0, 0.0]])

    class MockStore:
        def __init__(self):
            self.llm = MockLLM()
            self.cfg = SimpleNamespace(top_k_chunks=1)

            self.embeddings = np.array([
                [1.0, 0.0],
                [0.8, 0.6]
            ])

            self.chunks = [
                {"doc_id": "doc1", "page": 1, "text": "Document 1"},
                {"doc_id": "doc2", "page": 1, "text": "Document 2"}
            ]

            self.graph_calls = 0

        def _bm25_scores(self, question):
            return np.array([0.0, 1.0])

        def _graph_retrieve(self, question):
            self.graph_calls += 1
            return [
                {
                    "subject": "Company A",
                    "relation": "acquired",
                    "object": "Company B"
                }
            ]

    passed = 0

    for method_id, method in METHODS.items():

        store = MockStore()
        adapter = RetrievalAdapter(store, method)

        result = adapter.retrieve("Test question")

        expected_doc = (
            "doc1" if method_id == "M1" else "doc2"
        )

        assert len(result["chunks"]) == 1
        assert result["chunks"][0]["doc_id"] == expected_doc
        assert bool(result["triplets"]) == method.use_graph
        assert store.graph_calls == int(method.use_graph)

        print(f"{method_id}: {method.name} - PASS")
        passed += 1

    print(f"\nFINAL RESULT: {passed}/5 tests passed")
