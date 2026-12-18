from typing import Literal

from pydantic import Field, field_validator

from app.schemas.base import StrictSchema


class HiringRequest(StrictSchema):
    role: str = Field(min_length=2, max_length=150)
    location: str = Field(min_length=2, max_length=150)

    seniority: str | None = None

    work_mode: Literal[
        "remote",
        "hybrid",
        "on_site",
        "any",
    ] = "any"

    currency: str = "INR"

    salary_period: Literal[
        "hourly",
        "monthly",
        "yearly",
    ] = "yearly"

    @field_validator("role", "location")
    @classmethod
    def validate_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value cannot be blank")

        return value.strip()


class HiringRequestDraft(StrictSchema):
    """Allows incomplete requests while clarification is pending."""

    role: str | None = Field(default=None, max_length=150)
    location: str | None = Field(default=None, max_length=150)

    seniority: str | None = None

    work_mode: Literal[
        "remote",
        "hybrid",
        "on_site",
        "any",
    ] = "any"

    currency: str = "USD"

    salary_period: Literal[
        "hourly",
        "monthly",
        "yearly",
    ] = "yearly"

    @field_validator("role", "location")
    @classmethod
    def normalize_optional_text(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None


class ClarificationQuestion(StrictSchema):
    question_id: str
    question: str
    reason: str


class SearchPlan(StrictSchema):
    search_titles: list[str] = Field(min_length=1)

    location: str

    date_range_days: int = Field(
        default=30,
        ge=1,
        le=365,
    )

    target_postings: int = Field(
        default=100,
        ge=1,
        le=500,
    )

    seniority: str | None = None

    work_mode: str = "any"