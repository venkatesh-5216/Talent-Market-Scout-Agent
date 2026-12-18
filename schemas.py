
from pydantic import Field

from app.schemas.base import StrictSchema


class JudgeDimension(StrictSchema):
    score: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=10)


class LLMJudgeResult(StrictSchema):
    role_location_relevance: JudgeDimension

    evidence_grounding: JudgeDimension

    hiring_outlook_consistency: JudgeDimension

    unsupported_claims: list[str] = Field(default_factory=list)

    strengths: list[str] = Field(default_factory=list)

    concerns: list[str] = Field(default_factory=list)

    overall_assessment: str = Field(min_length=20)
