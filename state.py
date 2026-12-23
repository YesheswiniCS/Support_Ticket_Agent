"""Typed state shared by the ticket triage graph."""

from typing import Literal, TypedDict


Category = Literal["billing", "bug", "access", "other"]
Priority = Literal["low", "medium", "high"]
Status = Literal["new", "approved", "escalated"]


class TicketState(TypedDict, total=False):
    ticket_id: str
    message: str
    category: Category
    priority: Priority
    retrieved_docs: list[dict[str, str]]
    draft_reply: str
    critique: str
    attempts: int
    status: Status
    approved: bool
    audit_log: list[dict[str, str]]
