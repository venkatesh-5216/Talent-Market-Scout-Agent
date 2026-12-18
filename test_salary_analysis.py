
from decimal import Decimal
from app.services.salary_analysis import extract_salary_observations

import pytest

from app.services.salary_analysis import (
    analyze_salary,
    calculate_percentile,
    get_representative_salary,
)


def make_posting(
    salary_min=None,
    salary_max=None,
    currency="INR",
    period="yearly",
):
    return {
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": currency,
        "salary_period": period,
    }


# Representative salary tests

def test_representative_salary_uses_midpoint():
    result = get_representative_salary(
        Decimal("40000"),
        Decimal("60000"),
    )

    assert result == Decimal("50000")


def test_representative_salary_uses_minimum_when_maximum_missing():
    result = get_representative_salary(
        Decimal("40000"),
        None,
    )

    assert result == Decimal("40000")


def test_representative_salary_uses_maximum_when_minimum_missing():
    result = get_representative_salary(
        None,
        Decimal("60000"),
    )

    assert result == Decimal("60000")


def test_representative_salary_returns_none_when_both_missing():
    result = get_representative_salary(None, None)

    assert result is None


# Percentile tests

def test_calculate_median():
    values = [
        Decimal("40000"),
        Decimal("50000"),
        Decimal("60000"),
        Decimal("70000"),
        Decimal("80000"),
    ]

    assert calculate_percentile(
        values,
        Decimal("0.50"),
    ) == Decimal("60000")


def test_calculate_lower_quartile():
    values = [
        Decimal("40000"),
        Decimal("50000"),
        Decimal("60000"),
        Decimal("70000"),
        Decimal("80000"),
    ]

    assert calculate_percentile(
        values,
        Decimal("0.25"),
    ) == Decimal("50000")


def test_calculate_upper_quartile():
    values = [
        Decimal("40000"),
        Decimal("50000"),
        Decimal("60000"),
        Decimal("70000"),
        Decimal("80000"),
    ]

    assert calculate_percentile(
        values,
        Decimal("0.75"),
    ) == Decimal("70000")


def test_calculate_percentile_with_empty_values():
    assert calculate_percentile(
        [],
        Decimal("0.50"),
    ) is None


def test_calculate_percentile_with_single_value():
    assert calculate_percentile(
        [Decimal("50000")],
        Decimal("0.50"),
    ) == Decimal("50000")


# Salary analysis tests

def test_analyze_salary_calculates_statistics():
    postings = [
        make_posting(Decimal("40000"), Decimal("40000")),
        make_posting(Decimal("50000"), Decimal("50000")),
        make_posting(Decimal("60000"), Decimal("60000")),
        make_posting(Decimal("70000"), Decimal("70000")),
        make_posting(Decimal("80000"), Decimal("80000")),
    ]

    result = analyze_salary(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert result["median"] == Decimal("60000")
    assert result["lower_quartile"] == Decimal("50000")
    assert result["upper_quartile"] == Decimal("70000")
    assert result["disclosed_salary_count"] == 5


def test_analyze_salary_excludes_currency_mismatch():
    postings = [
        make_posting(
            Decimal("50000"),
            Decimal("50000"),
            currency="INR",
        ),
        make_posting(
            Decimal("60000"),
            Decimal("60000"),
            currency="USD",
        ),
    ]

    result = analyze_salary(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert result["disclosed_salary_count"] == 1
    assert result["excluded_currency_count"] == 1


def test_analyze_salary_excludes_period_mismatch():
    postings = [
        make_posting(
            Decimal("50000"),
            Decimal("50000"),
            period="yearly",
        ),
        make_posting(
            Decimal("60000"),
            Decimal("60000"),
            period="monthly",
        ),
    ]

    result = analyze_salary(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert result["disclosed_salary_count"] == 1
    assert result["excluded_period_count"] == 1


def test_analyze_salary_excludes_missing_salary_values():
    postings = [
        make_posting(None, None),
        make_posting(Decimal("50000"), Decimal("50000")),
    ]

    result = analyze_salary(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert result["disclosed_salary_count"] == 1
    assert result["excluded_missing_count"] == 1


def test_analyze_salary_with_empty_postings():
    result = analyze_salary(
        postings=[],
        currency="INR",
        period="yearly",
    )

    assert result["median"] is None
    assert result["lower_quartile"] is None
    assert result["upper_quartile"] is None
    assert result["disclosed_salary_count"] == 0


def test_analyze_salary_excludes_invalid_salary_values():
    postings = [
        make_posting(Decimal("-100"), Decimal("-100")),
        make_posting(Decimal("NaN"), Decimal("NaN")),
    ]

    result = analyze_salary(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert result["disclosed_salary_count"] == 0
    assert result["excluded_missing_count"] == 2

def test_extract_salary_observations():
    postings = [
        {
            "posting_id": "job-1",
            "salary_min": Decimal("800000"),
            "salary_max": Decimal("1200000"),
            "salary_currency": "INR",
            "salary_period": "yearly",
        },
        {
            "posting_id": "job-2",
            "salary_min": Decimal("1000000"),
            "salary_max": Decimal("1400000"),
            "salary_currency": "INR",
            "salary_period": "yearly",
        },
    ]

    result = extract_salary_observations(
        postings=postings,
        currency="INR",
        period="yearly",
    )

    assert len(result) == 2
    assert result[0]["salary"] == Decimal("1000000")
    assert result[1]["salary"] == Decimal("1200000")