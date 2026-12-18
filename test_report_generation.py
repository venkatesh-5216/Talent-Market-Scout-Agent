from app.schemas.analysis import (SkillObservation, SalaryStatistics, MarketInsight,MarketRecommendations,SalaryRecommendation)
from app.services.report_generation import rank_skills,build_salary_recommendation,render_markdown_report
from decimal import Decimal
from app.schemas.reports import MarketBrief, RunNotes

def test_rank_skills_by_distinct_posting_evidence():
    observations = [
        SkillObservation(
            skill="Python",
            evidence_posting_ids=["101", "102", "102"],
        ),
        SkillObservation(
            skill="FastAPI",
            evidence_posting_ids=["101", "102", "103"],
        ),
        SkillObservation(
            skill="python",
            evidence_posting_ids=["103"],
        ),
    ]

    result = rank_skills(observations)

    assert result == ["FastAPI", "Python"]


def test_rank_skills_returns_empty_list_for_empty_input():
    assert rank_skills([]) == []


def test_rank_skills_rejects_invalid_limit():
    import pytest

    with pytest.raises(ValueError):
        rank_skills([], limit=0)

def test_build_salary_recommendation():
    statistics = SalaryStatistics(
        median=Decimal("120000"),
        lower_quartile=Decimal("90000"),
        upper_quartile=Decimal("150000"),
        currency="INR",
        period="yearly",
        disclosed_salary_count=40,
    )

    result = build_salary_recommendation(statistics)

    assert result.minimum == Decimal("90000")
    assert result.maximum == Decimal("150000")
    assert result.currency == "INR"
    assert result.period == "yearly"
    assert result.evidence_count == 40


def test_build_salary_recommendation_without_salary_data():
    statistics = SalaryStatistics(
        median=None,
        lower_quartile=None,
        upper_quartile=None,
        currency="INR",
        period="yearly",
        disclosed_salary_count=0,
    )

    result = build_salary_recommendation(statistics)

    assert result.minimum is None
    assert result.maximum is None
    assert result.evidence_count == 0

def create_market_brief() -> MarketBrief:
    return MarketBrief(
        summary=(
            "Python backend hiring demand is strong in Bengaluru, "
            "with recurring demand for API development."
        ),
        salary_disclosure_rate=60.0,
        insights=[
            MarketInsight(
                claim="Python backend roles show consistent demand.",
                confidence="high",
                posting_count=12,
                sample_size=20,
                evidence_posting_ids=["101", "102"],
                explanation="Multiple relevant postings mention Python.",
            )
        ],
        recommendations=MarketRecommendations(
            suggested_job_title="Python Backend Developer",
            salary_band=SalaryRecommendation(
                minimum=Decimal("900000"),
                maximum=Decimal("1500000"),
                currency="INR",
                period="yearly",
                evidence_count=12,
            ),
            top_skills=["FastAPI", "Python", "PostgreSQL"],
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason=(
            "Several employers are seeking similar backend skills, "
            "creating competition for qualified candidates."
        ),
        run_notes=RunNotes(
            questions_asked=["What experience level is required?"],
            answers_given={
                "What experience level is required?": "Mid-level"
            },
            postings_analyzed=20,
            assumptions=["The requested location is Bengaluru."],
            limitations=["Some postings did not disclose salary."],
            search_attempts=2,
        ),
    )

def test_render_markdown_report_contains_all_sections():
    brief = create_market_brief()

    result = render_markdown_report(brief)

    expected_sections = [
        "# Talent Market Scout Report",
        "## Market Summary",
        "## Demand & Market Insights",
        "## Compensation Analysis",
        "## Most Requested Skills",
        "## Hiring Recommendations",
        "## Hiring Outlook",
        "## Research Notes & Limitations",
    ]

    for section in expected_sections:
        assert section in result


def test_render_markdown_report_contains_market_data():
    brief = create_market_brief()

    result = render_markdown_report(brief)

    assert "Python Backend Developer" in result
    assert "FastAPI" in result
    assert "Python" in result
    assert "60.00%" in result
    assert "INR 900,000 – INR 1,500,000" in result
    assert "Competitive" in result
    assert "20" in result


def test_render_markdown_report_handles_missing_salary_data():
    brief = create_market_brief()

    brief.recommendations.salary_band.minimum = None
    brief.recommendations.salary_band.maximum = None
    brief.recommendations.salary_band.evidence_count = 0
    brief.salary_disclosure_rate = 0.0

    result = render_markdown_report(brief)

    assert "Not available due to insufficient valid salary data." in result
    assert "0.00%" in result


def test_render_markdown_report_handles_empty_insights_and_skills():
    brief = create_market_brief()

    brief.insights = []
    brief.recommendations.top_skills = []

    result = render_markdown_report(brief)

    assert "No reliable market insights" in result
    assert "No sufficiently supported skills" in result


def test_render_markdown_report_handles_empty_run_notes():
    brief = create_market_brief()

    brief.run_notes.questions_asked = []
    brief.run_notes.answers_given = {}
    brief.run_notes.assumptions = []
    brief.run_notes.limitations = []

    result = render_markdown_report(brief)

    assert "No clarification questions were required." in result
    assert "No clarification answers were recorded." in result
    assert "No additional assumptions recorded." in result
    assert "No additional limitations recorded." in result