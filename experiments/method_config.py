
from dataclasses import dataclass


@dataclass(frozen=True)
class MethodConfig:
    method_id: str
    name: str
    retrieval: str
    use_graph: bool
    self_correction: bool
    targeted_retrieval: bool


METHODS = {
    "M1": MethodConfig(
        "M1", "Vector RAG",
        "vector", False, False, False
    ),

    "M2": MethodConfig(
        "M2", "Hybrid RAG",
        "hybrid", False, False, False
    ),

    "M3": MethodConfig(
        "M3", "GraphRAG",
        "hybrid", True, False, False
    ),

    "M4": MethodConfig(
        "M4", "Self-Correcting Hybrid RAG",
        "hybrid", False, True, True
    ),

    "M5": MethodConfig(
        "M5", "Self-Correcting GraphRAG",
        "hybrid", True, True, True
    ),
}


MODEL = "qwen/qwen3.8-27b"
RANDOM_SEED = 42
TOP_K_CHUNKS = 3
MAX_HOPS = 2
MAX_GRAPH_TRIPLETS = 12
MAX_RETRIES = 2
FAITHFULNESS_THRESHOLD = 0.85
STRICT_VERIFICATION = True


if __name__ == "__main__":
    assert len(METHODS) == 5

    for method in METHODS.values():
        print(
            f"{method.method_id}: {method.name} | "
            f"Retrieval={method.retrieval} | "
            f"Graph={method.use_graph} | "
            f"Correction={method.self_correction}"
        )

    print("\nFixed model:", MODEL)
    print("Random seed:", RANDOM_SEED)
    print("METHOD CONFIGURATION TEST PASSED")

