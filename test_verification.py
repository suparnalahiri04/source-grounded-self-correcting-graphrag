from src.pipeline import (
    Config,
    SelfCorrectingEngine,
)


class MockLLM:
    def __init__(self, response):
        self.response = response

    def generate(self, prompt, temperature=0.0):
        return self.response


evidence = {
    "chunks": [
        {
            "text": "AlphaTech acquired Nexis Logistics."
        }
    ],
    "triplets": [],
}

tests = [
    (
        "Supported claim",
        '[{"claim": "AlphaTech acquired Nexis Logistics.", '
        '"supported": true}]',
        1.0,
    ),
    (
        "Unsupported claim",
        '[{"claim": "AlphaTech was fined $15 million.", '
        '"supported": false}]',
        0.0,
    ),
    (
        "Invalid JSON",
        "Invalid verification response",
        0.0,
    ),
    (
        "Empty claim list",
        "[]",
        0.0,
    ),
]

passed = 0

for name, response, expected in tests:

    llm = MockLLM(response)

    engine = SelfCorrectingEngine(
        llm=llm,
        store=None,
        cfg=Config(),
    )

    faithfulness, audits = engine._verify(
        "Test answer",
        evidence,
    )

    success = faithfulness == expected

    if success:
        passed += 1

    print(f"\nTest: {name}")
    print(f"Expected: {expected}")
    print(f"Actual: {faithfulness}")
    print(f"Status: {'PASS' if success else 'FAIL'}")

print(f"\nFINAL RESULT: {passed}/{len(tests)} tests passed")