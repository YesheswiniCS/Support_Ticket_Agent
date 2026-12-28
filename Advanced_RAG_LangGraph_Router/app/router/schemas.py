"""Small structured outputs returned by the router and grading steps."""

from typing import Literal

from pydantic import BaseModel, Field


RouteName = Literal["course_docs", "policy_docs", "web_search", "direct", "out_of_scope"]


class RouteDecision(BaseModel):
    route: RouteName
    reason: str = Field(description="A concise one-line reason for the selected route")


class ChunkGradeItem(BaseModel):
    index: int
    relevant: bool
    reason: str = Field(description="A short reason for the relevance decision")


class ChunkGradeBatch(BaseModel):
    grades: list[ChunkGradeItem]


class GroundingGrade(BaseModel):
    supported: bool
    reason: str = Field(description="A short explanation of whether the evidence supports the answer")
