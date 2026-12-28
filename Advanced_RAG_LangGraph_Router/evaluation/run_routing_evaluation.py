"""Evaluate the no-API routing fallback against the small labeled dataset."""

import json
from pathlib import Path

from app.router.router import route_by_rules


def main() -> None:
    dataset = Path(__file__).with_name("routing_questions.jsonl")
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = 0
    by_route: dict[str, dict[str, int]] = {}

    for case in cases:
        expected = case["expected_route"]
        predicted = route_by_rules(case["question"]).route
        result = by_route.setdefault(expected, {"correct": 0, "total": 0})
        result["total"] += 1
        if predicted == expected:
            correct += 1
            result["correct"] += 1

    accuracy = correct / len(cases) if cases else 0
    print(f"Offline rule-fallback accuracy: {correct}/{len(cases)} ({accuracy:.1%})")
    for route, result in sorted(by_route.items()):
        print(f"  {route}: {result['correct']}/{result['total']}")
    print("This measures the offline fallback only; it does not measure live structured-LLM routing.")
    report = {
        "mode": "offline_rule_fallback",
        "live_llm_routing_measured": False,
        "correct": correct,
        "total": len(cases),
        "accuracy": accuracy,
        "by_route": by_route,
    }
    Path(__file__).with_name("routing_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
