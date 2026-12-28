"""Measure the production structured router without its offline rule fallback."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage

from app.config import get_settings
from app.router import router


class FallbackAttempt(RuntimeError):
    """Marks a request where classify_question tried to use rule routing."""


def explain_failure(expected: str, predicted: str | None, failure_class: str | None) -> str | None:
    """Give a short cause for a failed live case without exposing exception text."""
    if failure_class == "RateLimitError":
        return "The configured provider rate limit prevented a structured route prediction."
    if failure_class:
        return f"The live structured route failed with {failure_class}; no fallback was allowed."
    if expected == "course_docs" and predicted == "direct":
        return "The router treated a course concept question as general coding help."
    if predicted is None:
        return "The live router returned no prediction."
    return f"The model selected {predicted} instead of {expected}."


def run_evaluation(output_path: Path) -> dict:
    dataset_path = Path(__file__).with_name("routing_questions.jsonl")
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    original_invoke = router.invoke_chat
    original_rules = router.route_by_rules
    provider_errors: list[str] = []

    def tracked_invoke(*args, **kwargs):
        try:
            return original_invoke(*args, **kwargs)
        except Exception as error:
            provider_errors.append(type(error).__name__)
            raise

    def no_rule_fallback(_question: str):
        raise FallbackAttempt("The live evaluation does not permit rule fallback.")

    router.invoke_chat = tracked_invoke
    router.route_by_rules = no_rule_fallback

    rows: list[dict] = []
    try:
        for case in cases:
            expected = case["expected_route"]
            errors_before = len(provider_errors)
            try:
                result = router.classify_question(
                    {
                        "question": case["question"],
                        "messages": [HumanMessage(content=case["question"])],
                        "force_llm_routing": True,
                    }
                )
                predicted = result["route"]
                route_reason = result.get("route_reason")
                failure_class = None
            except Exception as error:
                predicted = None
                route_reason = None
                if isinstance(error, FallbackAttempt):
                    failure_class = (
                        provider_errors[-1]
                        if len(provider_errors) > errors_before
                        else "StructuredOutputValidationError"
                    )
                else:
                    failure_class = type(error).__name__

            correct = predicted == expected
            rows.append(
                {
                    "question": case["question"],
                    "expected_route": expected,
                    "predicted_route": predicted,
                    "route_reason": route_reason,
                    "correct": correct,
                    "used_fallback": False,
                    "failure_class": failure_class,
                    "root_cause": None if correct else explain_failure(expected, predicted, failure_class),
                }
            )
    finally:
        router.invoke_chat = original_invoke
        router.route_by_rules = original_rules

    by_route: dict[str, dict[str, int | float]] = {}
    for row in rows:
        route = row["expected_route"]
        stats = by_route.setdefault(route, {"correct": 0, "total": 0, "accuracy": 0.0})
        stats["total"] += 1
        stats["correct"] += int(row["correct"])

    for stats in by_route.values():
        stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] else 0.0

    correct = sum(int(row["correct"]) for row in rows)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "live_structured_router_no_fallback",
        "provider": get_settings().llm_provider,
        "model": get_settings().ollama_model if get_settings().llm_provider == "ollama" else None,
        "target_accuracy": 0.85,
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows) if rows else 0.0,
        "target_met": (correct / len(rows) >= 0.85) if rows else False,
        "predictions_returned": sum(row["predicted_route"] is not None for row in rows),
        "provider_failures": sum(row["failure_class"] is not None for row in rows),
        "fallbacks": 0,
        "by_route": by_route,
        "failures": [row for row in rows if not row["correct"]],
        "results": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Live routing without fallback: {correct}/{len(rows)} ({report['accuracy']:.1%})")
    print("Fallbacks: 0 (disabled for this run)")
    for route, stats in sorted(by_route.items()):
        print(f"  {route}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%})")
    for row in report["failures"]:
        print(
            "  FAILURE: expected={expected_route} predicted={predicted_route} class={failure_class} question={question}".format(
                **row
            )
        )
    print(f"Detailed results: {output_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send one configured-provider routing request per dataset prompt.")
    parser.add_argument(
        "--output",
        default="evaluation/live_routing_results.json",
        help="Path for the JSON report (relative to the project folder by default).",
    )
    args = parser.parse_args()
    if not args.live:
        print("No provider request sent. Pass --live to run the measured structured-router evaluation.")
        return
    run_evaluation(Path(args.output))


if __name__ == "__main__":
    main()
