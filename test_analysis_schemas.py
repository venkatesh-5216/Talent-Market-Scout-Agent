
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas.analysis import (
    BatchAnalysis,
    SalaryStatistics,
)


def test_salary_statistics_accept_valid_data():
    result = SalaryStatistics(
        median=Decimal("1200000"),
        lower_quartile=Decimal("900000"),
        upper_quartile=Decimal("1500000"),
        currency="INR",
        period="yearly",
        disclosed_salary_count=20,
    )

    assert result.median == Decimal("1200000")
    assert result.disclosed_salary_count == 20


def test_salary_statistics_accept_missing_salary_data():
    result = SalaryStatistics(
        currency="INR",
        period="yearly",
        disclosed_salary_count=0,
    )

    assert result.median is None
    assert result.lower_quartile is None
    assert result.upper_quartile is None


def test_negative_disclosed_salary_count_is_rejected():
    with pytest.raises(ValidationError):
        SalaryStatistics(
            currency="INR",
            period="yearly",
            disclosed_salary_count=-1,
        )


def test_batch_analysis_accepts_valid_data():
    result = BatchAnalysis(
        batch_number=1,
        analyzed_posting_count=2,
        salary_statistics=SalaryStatistics(
            median=Decimal("1000000"),
            lower_quartile=Decimal("800000"),
            upper_quartile=Decimal("1200000"),
            currency="INR",
            period="yearly",
            disclosed_salary_count=2,
        ),
        skills=["Python", "FastAPI"],
        evidence_posting_ids=["101", "102"],
    )

    assert result.batch_number == 1
    assert result.analyzed_posting_count == 2
    assert result.skills == ["Python", "FastAPI"]


def test_batch_analysis_rejects_zero_batch_number():
    with pytest.raises(ValidationError):
        BatchAnalysis(
            batch_number=0,
            analyzed_posting_count=0,
            salary_statistics=SalaryStatistics(
                currency="INR",
                period="yearly",
                disclosed_salary_count=0,
            ),
        )
