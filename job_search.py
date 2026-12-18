
from datetime import datetime, timedelta, timezone
from typing import Any
from decimal import Decimal, InvalidOperation
import json
import time
from email.utils import parsedate_to_datetime

import httpx
from langchain_core.tools import tool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)
from app.config import get_settings
from threading import Lock

_ADZUNA_SEARCH_LOCK = Lock()
MAX_RETRY_DELAY_SECONDS = 30.0


class JobSearchInput(BaseModel):
    """Validated inputs for an Adzuna job search."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=2,
        max_length=150,
        description="Job title or keywords, such as Python Developer.",
    )

    location: str = Field(
        min_length=2,
        max_length=150,
        description="Target city or geographic market.",
    )

    results_per_page: int = Field(
        default=50,
        ge=1,
        le=100,
        description="Number of job postings to retrieve per API page.",
    )

    page: int = Field(
        default=1,
        ge=1,
        le=50,
        description="Starting Adzuna pagination page.",
    )

    target_postings: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Target number of valid, recent, unique postings.",
    )

    date_range_days: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Only include postings created within this many days.",
    )

    @field_validator("query", "location")
    @classmethod
    def validate_search_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query and location cannot be blank.")

        return value


def parse_posted_date(value: Any) -> datetime | None:
    """Parse an Adzuna posting date into a timezone-aware datetime."""

    if not isinstance(value, str) or not value.strip():
        return None

    try:
        parsed = datetime.fromisoformat(
            value.strip().replace("Z", "+00:00")
        )

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    except ValueError:
        return None



def normalize_adzuna_posting(
    item: dict[str, Any],
) -> dict[str, Any]:
    """Convert and validate an Adzuna response item."""

    if not isinstance(item, dict):
        raise ValueError("Adzuna returned an invalid posting object.")

    # Validate posting ID.
    raw_id = item.get("id")

    if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
        raise ValueError("Job posting must have a valid ID.")

    posting_id = str(raw_id).strip()

    if not posting_id:
        raise ValueError("Job posting ID cannot be blank.")

    # Validate job title.
    title = item.get("title")

    if not isinstance(title, str) or not title.strip():
        raise ValueError("Job posting must have a valid title.")

    title = title.strip()

    # Validate nested company information.
    company = item.get("company")

    if company is None:
        company = {}
    elif not isinstance(company, dict):
        raise ValueError("Adzuna returned invalid company information.")

    # Validate nested location information.
    location = item.get("location")

    if location is None:
        location = {}
    elif not isinstance(location, dict):
        raise ValueError("Adzuna returned invalid location information.")

    company_name = company.get("display_name") or "Unknown company"
    location_name = location.get("display_name") or "Unknown location"

    if not isinstance(company_name, str):
        raise ValueError("Adzuna returned an invalid company name.")

    if not isinstance(location_name, str):
        raise ValueError("Adzuna returned an invalid location name.")

    # Validate salary values.
    try:
        salary_min = (
            Decimal(str(item["salary_min"]))
            if item.get("salary_min") is not None
            else None
        )

        salary_max = (
            Decimal(str(item["salary_max"]))
            if item.get("salary_max") is not None
            else None
        )

    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Adzuna returned invalid salary values.") from None

    for salary in (salary_min, salary_max):
        if salary is not None and (
            not salary.is_finite() or salary < 0
        ):
            raise ValueError(
                "Salary must be a finite, non-negative value."
            )

    if (
        salary_min is not None
        and salary_max is not None
        and salary_min > salary_max
    ):
        raise ValueError("Minimum salary cannot exceed maximum salary.")

    return {
        "posting_id": posting_id,
        "title": title,
        "company": company_name.strip() or "Unknown company",
        "location": location_name.strip() or "Unknown location",
        "description": item.get("description") or "",
        "source_url": item.get("redirect_url"),
        "source_name": "Adzuna",
        "posted_at": item.get("created"),
        "salary_min": float(salary_min) if salary_min is not None else None,
        "salary_max": float(salary_max) if salary_max is not None else None,
        "salary_currency": "INR",
        "salary_period": None,
    }



def fetch_adzuna_page(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    page: int,
) -> dict[str, Any]:
    """Fetch and validate one Adzuna API page with bounded retries."""

    settings = get_settings()
    page_url = url.replace("/search/1", f"/search/{page}")

    for attempt in range(settings.ADZUNA_MAX_RETRIES + 1):
        try:
            response = client.get(
                page_url,
                params=params,
            )
            response.raise_for_status()
            break

        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            retryable = status_code == 429 or 500 <= status_code < 600

            if not retryable or attempt >= settings.ADZUNA_MAX_RETRIES:
                raise

            retry_after = exc.response.headers.get("Retry-After")
            delay = None

            if retry_after:
                try:
                    delay = max(0.0, float(retry_after))
                except ValueError:
                    try:
                        retry_date = parsedate_to_datetime(retry_after)
                        delay = max(
                            0.0,
                            (
                                retry_date
                                - datetime.now(timezone.utc)
                            ).total_seconds(),
                        )
                    except (TypeError, ValueError, OverflowError):
                        delay = None

            if delay is None:
                delay = (
                    settings.ADZUNA_RETRY_BASE_SECONDS * (2 ** attempt)
                )
            if delay > MAX_RETRY_DELAY_SECONDS:
               raise

            time.sleep(delay)

    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("Adzuna returned invalid JSON.") from exc

    if not isinstance(data, dict):
        raise RuntimeError(
            "Adzuna returned an unexpected response format."
        )

    results = data.get("results")

    if not isinstance(results, list):
        raise RuntimeError("Adzuna returned an invalid results list.")

    return data


@tool(args_schema=JobSearchInput)
def search_jobs(
    query: str,
    location: str,
    results_per_page: int = 50,
    page: int = 1,
    target_postings: int = 100,
    date_range_days: int = 30,
) -> dict[str, Any]:
    """
    Search recent job postings using the Adzuna Jobs API.

    Retrieves multiple pages when necessary, filters postings by
    date, and removes duplicate posting IDs.
    """

    settings = get_settings()

    if not settings.ADZUNA_APP_ID or not settings.ADZUNA_APP_KEY:
        raise ValueError("Adzuna API credentials are not configured.")

    url = (
        f"{settings.ADZUNA_BASE_URL}/jobs/"
        f"{settings.ADZUNA_COUNTRY}/search/1"
    )

    params = {
        "app_id": settings.ADZUNA_APP_ID,
        "app_key": settings.ADZUNA_APP_KEY,
        "results_per_page": results_per_page,
        "what": query.strip(),
        "where": location.strip(),
        "content-type": "application/json",
    }

    cutoff = datetime.now(timezone.utc) - timedelta(
        days=date_range_days
    )

    postings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    excluded_old = 0
    excluded_undated = 0
    pages_fetched = 0
    total_available = 0

    try:
        with _ADZUNA_SEARCH_LOCK, httpx.Client(
            timeout=settings.REQUEST_TIMEOUT_SECONDS
        ) as client:

            for current_page in range(page, 51):

                data = fetch_adzuna_page(
                    client=client,
                    url=url,
                    params=params,
                    page=current_page,
                )

                pages_fetched += 1
                total_available = data.get("count", total_available)

                results = data.get("results", [])

                if not results:
                    break

                for item in results:

                    if not isinstance(item, dict):
                        continue

                    posting_id = str(item.get("id", "")).strip()

                    if not posting_id or posting_id in seen_ids:
                        continue

                    # Track the ID before applying date filters.
                    # This prevents duplicate records from being counted again.
                    seen_ids.add(posting_id)

                    posted_at = parse_posted_date(item.get("created"))

                    if posted_at is None:
                        excluded_undated += 1
                        continue

                    if posted_at < cutoff:
                        excluded_old += 1
                        continue

                    posting = normalize_adzuna_posting(item)

                    postings.append(posting)

                    if len(postings) >= target_postings:
                        break

                if len(postings) >= target_postings:
                    break

                if len(results) < results_per_page:
                    break

    except httpx.TimeoutException:
        raise RuntimeError(
            "Adzuna API request timed out."
        ) from None

    except httpx.HTTPStatusError as exc:
        raise RuntimeError(
            f"Adzuna returned HTTP {exc.response.status_code}."
        ) from None

    except httpx.RequestError:
        raise RuntimeError(
            "Unable to connect to the Adzuna API."
        ) from None

    return {
        "query": query,
        "location": location,
        "target_postings": target_postings,
        "date_range_days": date_range_days,
        "cutoff_date": cutoff.isoformat(),
        "total_available": total_available,
        "returned_count": len(postings),
        "pages_fetched": pages_fetched,
        "excluded_old": excluded_old,
        "excluded_undated": excluded_undated,
        "target_met": len(postings) >= target_postings,
        "postings": postings,
    }

