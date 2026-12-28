"""Typed data passed from one LangGraph node to the next."""

from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AssistantState(TypedDict, total=False):
    question: str
    force_llm_routing: bool
    route: Literal["course_docs", "policy_docs", "web_search", "direct", "out_of_scope"]
    route_reason: str
    search_mode: Literal["course_docs", "policy_docs", "web_search", ""]
    search_query: str
    retrieval_error: str
    documents: list[Document]
    relevant_documents: list[Document]
    grade_reasons: list[str]
    retry_count: int
    answer: str
    sources: list[dict[str, str]]
    grounded: bool
    grounding_reason: str
    regeneration_count: int
    messages: Annotated[list[AnyMessage], add_messages]
