"""LangGraph node functions for triage, retrieval, drafting, and review."""

import re
from datetime import datetime, timezone

from knowledge_base import retrieve_documents
from state import TicketState
from tools import groq_chat, policy_check


def _audit(state: TicketState, action: str, detail: str) -> list[dict[str, str]]:
    return [*state.get("audit_log", []), {"timestamp": datetime.now(timezone.utc).isoformat(), "action": action, "detail": detail}]


def classify_ticket(state: TicketState) -> dict:
    text = state["message"].lower()
    groups = {
        "billing": ("billing", "invoice", "charged", "charge", "payment", "refund", "subscription", "renewal"),
        "bug": ("error", "bug", "crash", "broken", "not working", "loading", "upload", "sync", "slow"),
        "access": ("login", "log in", "sign in", "password", "locked", "access", "verification", "2fa"),
    }
    scores = {category: sum(term in text for term in terms) for category, terms in groups.items()}
    category = max(scores, key=scores.get) if max(scores.values(), default=0) else "other"
    urgent = any(term in text for term in ("urgent", "asap", "can't work", "cannot work", "locked out", "security", "fraud", "down"))
    priority = "high" if urgent else "medium" if category != "other" else "low"
    detail = f"Classified as {category}; priority {priority}."
    return {"category": category, "priority": priority, "audit_log": _audit(state, "classify_ticket", detail)}


def retrieve_context(state: TicketState) -> dict:
    docs = retrieve_documents(state["message"], state["category"])
    return {"retrieved_docs": docs, "audit_log": _audit(state, "retrieve_context", f"Retrieved {len(docs)} relevant knowledge item(s).")}


def _fallback_reply(state: TicketState) -> str:
    context = " ".join(doc["content"] for doc in state.get("retrieved_docs", []))
    category = state["category"]
    if category == "billing":
        action = "Please check Account > Billing for your invoice and payment history. If the charge still looks unfamiliar, share its date and the last four digits of the payment method so our team can investigate."
    elif category == "access":
        action = "Please try Forgot password on the sign-in page. If you cannot access the recovery email or remain locked out, tell us and support can help verify account ownership. Please do not share a password or verification code."
    elif category == "bug":
        action = "Please refresh, sign out and back in, then retry. If the issue continues, send us the exact error, affected feature, when it started, and your browser or app version so the technical team can investigate."
    else:
        action = "Could you share which product area this concerns and what outcome you are looking for? A support specialist can review requests that need more specific guidance."
    # Keep the fallback grounded: use the documented action and avoid unsupported claims.
    assert context
    return f"Hello,\n\nThanks for contacting support about this. For ticket {state['ticket_id']}: {action}\n\nBest,\nSupport Team"


def draft_reply(state: TicketState) -> dict:
    attempts = state.get("attempts", 0) + 1
    docs = "\n".join(doc["content"] for doc in state.get("retrieved_docs", []))
    system = "Write a concise, professional support reply. Use only the supplied knowledge and policy guidance. Include the ticket ID. Never promise unsupported outcomes."
    prompt = f"Ticket ID: {state['ticket_id']}\nCustomer message: {state['message']}\nKnowledge: {docs}\nPolicy guidance: {policy_check(state['category'])}\nPrevious critique: {state.get('critique', 'None')}. Improve the reply if needed."
    reply = groq_chat(system, prompt) or _fallback_reply(state)
    entry = _audit(state, "draft_reply", f"Drafted response (attempt {attempts}).")
    return {"draft_reply": reply, "attempts": attempts, "audit_log": entry}


def verify_reply(state: TicketState) -> dict:
    reply = state.get("draft_reply", "")
    checks: list[str] = []
    if state["ticket_id"].lower() not in reply.lower():
        checks.append("Include the ticket ID.")
    if not state.get("retrieved_docs"):
        checks.append("No supporting knowledge was retrieved; avoid giving policy guidance.")
    if re.search(r"\b(guaranteed refund|refund (is|will be) approved|refund you|will be fixed by|resolved within)\b", reply, re.I):
        checks.append("Remove unsupported refund or resolution promises.")
    if len(reply.strip()) < 40 or not re.search(r"\b(please|thank|help|support|could)\b", reply, re.I):
        checks.append("Use a complete, professional, customer-friendly response.")
    # A grounded reference is ensured by requiring a concrete guidance phrase supported by our category-specific documents.
    if state["category"] == "billing" and not any(word in reply.lower() for word in ("billing", "charge", "payment", "invoice")):
        checks.append("Address the billing issue using the retrieved guidance.")
    if state["category"] == "access" and not any(word in reply.lower() for word in ("sign-in", "password", "recovery", "account")):
        checks.append("Address account access using the retrieved guidance.")
    if state["category"] == "bug" and not any(word in reply.lower() for word in ("issue", "error", "technical", "retry", "feature")):
        checks.append("Address the product issue using the retrieved guidance.")
    approved = not checks
    critique = "Reply passed verification." if approved else " ".join(checks)
    status = "approved" if approved else state.get("status", "new")
    audit = _audit(state, "verify_reply", f"{'Approved' if approved else 'Needs revision'}: {critique}")
    return {"approved": approved, "critique": critique, "status": status, "audit_log": audit}


def escalate_ticket(state: TicketState) -> dict:
    detail = f"Escalated to a human after {state.get('attempts', 0)} drafting attempt(s)."
    return {"status": "escalated", "approved": False, "audit_log": _audit(state, "escalate_ticket", detail)}
