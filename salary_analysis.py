
from typing import Any
from decimal import Decimal, InvalidOperation


def get_representative_salary(
    salary_min: Decimal | None,
    salary_max: Decimal | None,
) -> Decimal | None:
    """Return one representative salary value for a posting."""

    if salary_min is None and salary_max is None:
        return None

    if salary_min is not None and salary_max is not None:
        return (salary_min + salary_max) / Decimal("2")

    return salary_min if salary_min is not None else salary_max


def calculate_percentile(
    values: list[Decimal],
    percentile: Decimal,
) -> Decimal | None:
    """Calculate a percentile using linear interpolation."""

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)

    fraction = position - Decimal(lower_index)

    return (
        ordered[lower_index]
        + (ordered[upper_index] - ordered[lower_index]) * fraction
    )

def to_decimal(value: Any) -> Decimal | None:
    """Safely convert a numeric value to Decimal."""

    if value is None or isinstance(value, bool):
        return None

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None

    if not result.is_finite() or result < 0:
        return None

    return result


def analyze_salary(
    postings: list[dict[str, Any]],
    currency: str,
    period: str,
) -> dict[str, Any]:
    """Calculate salary statistics for matching disclosed salaries."""

    salaries: list[Decimal] = []

    excluded_currency = 0
    excluded_period = 0
    excluded_missing = 0

    for posting in postings:
        if posting.get("salary_currency") != currency:
            excluded_currency += 1
            continue

        if posting.get("salary_period") != period:
            excluded_period += 1
            continue

        salary_min = to_decimal(posting.get("salary_min"))
        salary_max = to_decimal(posting.get("salary_max"))

        salary = get_representative_salary(
            salary_min=salary_min,
            salary_max=salary_max,
        )

        if salary is None:
            excluded_missing += 1
            continue

        if not salary.is_finite() or salary < 0:
            excluded_missing += 1
            continue

        salaries.append(salary)

    return {
        "median": calculate_percentile(
            salaries, Decimal("0.50")
        ),
        "lower_quartile": calculate_percentile(
            salaries, Decimal("0.25")
        ),
        "upper_quartile": calculate_percentile(
            salaries, Decimal("0.75")
        ),
        "currency": currency,
        "period": period,
        "disclosed_salary_count": len(salaries),
        "excluded_currency_count": excluded_currency,
        "excluded_period_count": excluded_period,
        "excluded_missing_count": excluded_missing,
    }


def extract_salary_observations(
    postings: list[dict[str, Any]],
    currency: str,
    period: str,
) -> list[dict[str, Any]]:
    """Extract valid representative salaries with posting-level evidence."""

    observations = []

    for posting in postings:
        posting_id = posting.get("posting_id")

        if posting_id is None or not str(posting_id).strip():
            continue

        if posting.get("salary_currency") != currency:
            continue

        if posting.get("salary_period") != period:
            continue

        salary = get_representative_salary(
            to_decimal(posting.get("salary_min")),
            to_decimal(posting.get("salary_max")),
        )

        if salary is None:
            continue

        observations.append({
            "posting_id": str(posting_id),
            "salary": salary,
            "currency": currency,
            "period": period,
        })

    return observations