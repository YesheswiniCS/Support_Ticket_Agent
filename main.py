"""Command line interface for Support Ticket Triage & Draft-with-Retry Agent."""

import json
import uuid
from pathlib import Path

from graph import ticket_graph

OUTPUT_DIR = Path(__file__).parent / "outputs"


def process_ticket(message: str, ticket_id: str | None = None) -> dict:
    ticket_id = ticket_id or f"TKT-{uuid.uuid4().hex[:8].upper()}"
    initial = {"ticket_id": ticket_id, "message": message, "attempts": 0, "status": "new", "approved": False, "audit_log": []}
    result = ticket_graph.invoke(initial)
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"{ticket_id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    print("Support Ticket Triage & Draft-with-Retry Agent")
    print("Enter a ticket message. Submit an empty line to quit.\n")
    while True:
        try:
            message = input("Ticket: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not message:
            break
        result = process_ticket(message)
        print(f"\nTicket: {result['ticket_id']} | Category: {result['category']} | Priority: {result['priority']}")
        print(f"Status: {result['status']} | Draft attempts: {result['attempts']}\n")
        print(result.get("draft_reply", "No reply was produced."))
        if result["status"] == "escalated":
            print("\nThis ticket needs review by a human support specialist.")
        print(f"\nAudit saved to outputs/{result['ticket_id']}.json\n")


if __name__ == "__main__":
    main()
