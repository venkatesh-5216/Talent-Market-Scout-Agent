
from decimal import Decimal

import pytest

from app.graph.builder import generate_report_node
from app.schemas import BriefNarrative
from app.schemas.analysis import (
    MarketInsight,
    SalaryStatistics,
    SkillObservation,
)


class FakeStructuredModel:
    """Mock the model that returns structured narrative output."""

    def __init__(self, response):
        self.response = response
        self.received_prompt = None

    def invoke(self, prompt):
        self.received_prompt = prompt
        return self.response


class FakeModel:
    """Mock the Gemini model's structured-output interface."""

    def __init__(self, response):
        self.structured_model = FakeStructuredModel(response)
        self.received_schema = None

    def with_structured_output(self, schema):
        self.received_schema = schema
        return self.structured_model


def create_aggregated_results():
    return {
        "analyzed_posting_count": 3,
        "salary_statistics": SalaryStatistics(
            median=Decimal("1200000"),
            lower_quartile=Decimal("1000000"),
            upper_quartile=Decimal("1500000"),
            currency="INR",
            period="yearly",
            disclosed_salary_count=2,
        ),
        "skill_observations": [
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["101", "102", "102"],
            ),
            SkillObservation(
                skill="FastAPI",
                evidence_posting_ids=["101", "102", "103"],
            ),
            SkillObservation(
                skill="PostgreSQL",
                evidence_posting_ids=["101"],
            ),
        ],
        "demand_observations": [
            MarketInsight(
                claim="Python backend roles show consistent demand.",
                confidence="high",
                posting_count=3,
                sample_size=3,
                evidence_posting_ids=["101", "102", "103"],
                explanation="All three analyzed postings mention Python.",
            )
        ],
        "limitations": [
            "Only three relevant postings were available."
        ],
    }


def create_state():
    return {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
        },
        "aggregated_results": create_aggregated_results(),
        "search_attempt": 2,
        "questions_asked": ["What seniority level are you targeting?"],
        "clarification_answers": {
            "seniority": "Mid-level",
        },
        "assumptions": ["The search is limited to Bengaluru."],
        "warnings": ["The available sample is relatively small."],
        "errors": [],
    }


def create_fake_model():
    narrative = BriefNarrative(
        summary=(
            "Python backend roles show demand across the analyzed "
            "Bengaluru postings. The available sample is small, "
            "so the findings should be interpreted cautiously."
        ),
        hiring_outlook="Competitive",
        hiring_outlook_reason=(
            "The analyzed postings show recurring demand for Python "
            "and API development, but the sample is too small to "
            "establish a broader market trend."
        ),
    )

    return FakeModel(narrative)


def test_generate_report_node_returns_complete_report():
    state = create_state()
    model = create_fake_model()

    result = generate_report_node(state, model)

    assert result["execution_status"] == "report_completed"

    assert result["final_brief"] is not None
    assert result["markdown_report"]

    brief = result["final_brief"]

    assert brief["summary"].startswith(
        "Python backend roles show demand"
    )

    assert brief["hiring_outlook"] == "Competitive"

    assert brief["salary_disclosure_rate"] == 66.67

    assert brief["recommendations"]["suggested_job_title"] == (
        "Python Backend Developer"
    )

    assert brief["recommendations"]["salary_band"]["minimum"] == "1000000"
    assert brief["recommendations"]["salary_band"]["maximum"] == "1500000"

    assert brief["recommendations"]["top_skills"] == [
        "FastAPI",
        "Python",
        "PostgreSQL",
    ]

    assert brief["run_notes"]["postings_analyzed"] == 3
    assert brief["run_notes"]["search_attempts"] == 3

    assert (
        "The available sample is relatively small."
        in brief["run_notes"]["limitations"]
    )

    assert "# Talent Market Scout Report" in result["markdown_report"]


def test_generate_report_node_uses_structured_output():
    state = create_state()
    model = create_fake_model()

    generate_report_node(state, model)

    assert model.received_schema is BriefNarrative


def test_generate_report_node_passes_market_evidence_to_model():
    state = create_state()
    model = create_fake_model()

    generate_report_node(state, model)

    prompt = model.structured_model.received_prompt

    assert "Python Backend Developer" in prompt
    assert "Bengaluru" in prompt
    assert "analyzed_posting_count" in prompt
    assert "Python" in prompt
    assert "1200000" in prompt
    assert "Only three relevant postings were available." in prompt


def test_generate_report_node_combines_all_limitations():
    state = create_state()
    state["warnings"] = ["Search returned limited results."]
    state["errors"] = ["One search attempt failed."]

    model = create_fake_model()

    result = generate_report_node(state, model)

    limitations = result["final_brief"]["run_notes"]["limitations"]

    assert "Only three relevant postings were available." in limitations
    assert "Search returned limited results." in limitations
    assert "One search attempt failed." in limitations


def test_generate_report_node_rejects_missing_aggregated_results():
    state = create_state()
    state.pop("aggregated_results")

    model = create_fake_model()

    with pytest.raises(
        ValueError,
        match="Aggregated results are required",
    ):
        generate_report_node(state, model)


def test_generate_report_node_rejects_empty_aggregated_results():
    state = create_state()
    state["aggregated_results"] = {}

    model = create_fake_model()

    with pytest.raises(
        ValueError,
        match="Aggregated results are required",
    ):
        generate_report_node(state, model)
