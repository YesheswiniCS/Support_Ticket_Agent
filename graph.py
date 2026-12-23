"""LangGraph workflow and retry routing."""

from langgraph.graph import END, START, StateGraph

from config import MAX_ATTEMPTS
from nodes import classify_ticket, draft_reply, escalate_ticket, retrieve_context, verify_reply
from state import TicketState


def _after_verify(state: TicketState) -> str:
    if state.get("approved"):
        return "done"
    if state.get("attempts", 0) < MAX_ATTEMPTS:
        return "retry"
    return "escalate"


def build_graph():
    builder = StateGraph(TicketState)
    builder.add_node("classify_ticket", classify_ticket)
    builder.add_node("retrieve_context", retrieve_context)
    builder.add_node("draft_reply", draft_reply)
    builder.add_node("verify_reply", verify_reply)
    builder.add_node("escalate_ticket", escalate_ticket)
    builder.add_edge(START, "classify_ticket")
    builder.add_edge("classify_ticket", "retrieve_context")
    builder.add_edge("retrieve_context", "draft_reply")
    builder.add_edge("draft_reply", "verify_reply")
    builder.add_conditional_edges("verify_reply", _after_verify, {"done": END, "retry": "draft_reply", "escalate": "escalate_ticket"})
    builder.add_edge("escalate_ticket", END)
    return builder.compile()


ticket_graph = build_graph()
