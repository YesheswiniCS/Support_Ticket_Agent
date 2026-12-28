"""Pydantic models used at the HTTP boundary."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=120)


class Source(BaseModel):
    name: str
    locator: str
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    route: str
    route_reason: str
    retrieval_mode: str
    thread_id: str
    sources: list[Source] = Field(default_factory=list)


class IngestResponse(BaseModel):
    message: str
    chunks_indexed: int
