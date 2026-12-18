from typing import Literal

from pydantic import Field

from app.schemas.base import StrictSchema
from app.schemas.analysis import (
    MarketInsight,
    MarketRecommendations,
)


class RunNotes(StrictSchema):
    questions_asked: list[str] = Field(default_factory=list)

    answers_given: dict[str, str] = Field(
        default_factory=dict
    )

    postings_analyzed: int = Field(ge=0)

    assumptions: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(default_factory=list)

    search_attempts: int = Field(ge=0)


class MarketBrief(StrictSchema):
    summary: str

    salary_disclosure_rate: float = Field(
    ge=0,
    le=100,
)

    insights: list[MarketInsight]

    recommendations: MarketRecommendations

    hiring_outlook: Literal[
        "Favourable",
        "Competitive",
        "Hard to fill",
    ]

    hiring_outlook_reason: str

    run_notes: RunNotes

class BriefNarrative(StrictSchema):
    """LLM-generated narrative based on aggregated market evidence."""

    summary: str = Field(min_length=20)

    hiring_outlook: Literal[
        "Favourable",
        "Competitive",
        "Hard to fill",
    ]

    hiring_outlook_reason: str = Field(min_length=20)