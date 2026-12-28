"""Optional live faithfulness run. It makes model requests only with --live."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.router.router import assistant_graph


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send requests to the configured LLM and (where routed) web search provider.",
    )
    args = parser.parse_args()
    if not args.live:
        print("No model or web requests sent. Re-run with --live after confirming provider usage and possible charges.")
        return

    dataset = Path(__file__).with_name("faithfulness_questions.jsonl")
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = 0
    grounded_answers = 0
    rows: list[dict[str, object]] = []
    for index, case in enumerate(cases, start=1):
        thread_id = f"faithfulness-{uuid4()}"
        try:
            result = assistant_graph.invoke(
                {"question": case["question"], "messages": [HumanMessage(content=case["question"])]},
                config={"configurable": {"thread_id": thread_id}},
            )
            failure_class = None
        except Exception as error:
            result = {}
            failure_class = type(error).__name__
        supported = bool(result.get("grounded", False))
        answer = str(result.get("answer", ""))
        is_answer = not answer.startswith("I don't know.")
        expected_answerable = bool(case["expected_answerable"])
        case_correct = supported and is_answer == expected_answerable
        correct += int(case_correct)
        grounded_answers += int(supported and is_answer)
        rows.append(
            {
                "case": index,
                "route": result.get("route"),
                "grounded": supported,
                "expected_answerable": expected_answerable,
                "correct": case_correct,
                "answer": answer,
                "failure_class": failure_class,
            }
        )

    output = Path(__file__).with_name("faithfulness_results.json")
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    accuracy = correct / len(cases) if cases else 0
    print(f"Answerability and grounding agreement: {correct}/{len(cases)} ({accuracy:.1%})")
    print(f"Generated answers that passed the grounding check: {grounded_answers}")
    print(f"Cases with runtime failures: {sum(row['failure_class'] is not None for row in rows)}")
    print(f"Detailed results: {output}")


if __name__ == "__main__":
    main()
