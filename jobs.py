from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import AnyHttpUrl

from app.schemas.base import StrictSchema


class JobPosting(StrictSchema):
    posting_id: str

    title: str
    company: str
    location: str

    description: str = ""

    source_url: AnyHttpUrl

    source_name: str

    posted_at: datetime | None = None

    salary_min: Decimal | None = None
    salary_max: Decimal | None = None

    salary_currency: str | None = None

    salary_period: Literal[
        "hourly",
        "daily",
        "weekly",
        "monthly",
        "yearly",
    ] | None = None