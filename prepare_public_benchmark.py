
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
SAMPLE_SIZE = 100

BASE_DIR = Path("data/benchmark/public")
INPUT_FILE = BASE_DIR / "MultiHopRAG.json"
OUTPUT_FILE = BASE_DIR / "sample_100.json"

with INPUT_FILE.open(encoding="utf-8") as f:
    questions = json.load(f)

groups = defaultdict(list)

for index, question in enumerate(questions):
    groups[question["question_type"]].append(
        {**question, "original_index": index}
    )

total = len(questions)

# Calculate proportional allocation
quotas = {
    category: SAMPLE_SIZE * len(items) / total
    for category, items in groups.items()
}

allocation = {
    category: int(quota)
    for category, quota in quotas.items()
}

# Allocate remaining slots by largest remainder
remaining = SAMPLE_SIZE - sum(allocation.values())

ranked = sorted(
    quotas,
    key=lambda c: (-(quotas[c] - allocation[c]), c)
)

for category in ranked[:remaining]:
    allocation[category] += 1

# Reproducible stratified sampling
rng = random.Random(SEED)
selected = []

for category in sorted(groups):
    selected.extend(
        rng.sample(groups[category], allocation[category])
    )

rng.shuffle(selected)

assert len(selected) == SAMPLE_SIZE
assert len({q["original_index"] for q in selected}) == SAMPLE_SIZE

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    json.dump(selected, f, indent=2, ensure_ascii=False)

print("Original questions:", total)
print("Original distribution:")
print(dict(Counter(q["question_type"] for q in questions)))

print("\nSelected questions:", len(selected))
print("Selected distribution:")
print(dict(Counter(q["question_type"] for q in selected)))

print("\nRandom seed:", SEED)
print("Saved to:", OUTPUT_FILE)
print("BENCHMARK SAMPLING SUCCESSFUL")
