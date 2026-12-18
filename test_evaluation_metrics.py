
from decimal import Decimal

import pytest

from evaluations.metrics import evaluate_report
from evaluations.runner import evaluate_workflow_state
from evaluations.runner import (
    evaluate_workflow_state,
    evaluate_workflow_with_judge,
)

def make_evaluation_data():
    eligible_postings = [
        {"posting_id": "job-1"},
        {"posting_id": "job-2"},
    ]

    final_brief = {
        "summary": "Backend hiring demand is supported by the available postings.",
        "salary_disclosure_rate": 100.0,
        "insights": [
            {
                "claim": "Backend roles require database experience.",
                "confidence": "high",
                "posting_count": 2,
                "sample_size": 2,
                "evidence_posting_ids": ["job-1", "job-2"],
                "explanation": "Both postings mention database experience.",
            }
        ],
        "recommendations": {
            "suggested_job_title": "Backend Developer",
            "salary_band": {
                "minimum": "125",
                "maximum": "175",
                "currency": "INR",
                "period": "yearly",
                "evidence_count": 2,
            },
            "top_skills": ["PostgreSQL", "Python"],
        },
        "hiring_outlook": "Competitive",
        "hiring_outlook_reason": "The available postings indicate consistent demand.",
        "run_notes": {
            "questions_asked": [],
            "answers_given": {},
            "postings_analyzed": 2,
            "assumptions": [],
            "limitations": [],
            "search_attempts": 1,
        },
    }

    aggregated_results = {
        "analyzed_posting_count": 2,
        "salary_statistics": {
            "median": Decimal("150"),
            "lower_quartile": Decimal("125"),
            "upper_quartile": Decimal("175"),
            "currency": "INR",
            "period": "yearly",
            "disclosed_salary_count": 2,
        },
        "skill_observations": [
            {
                "skill": "PostgreSQL",
                "evidence_posting_ids": ["job-1", "job-2"],
            },
            {
                "skill": "Python",
                "evidence_posting_ids": ["job-1"],
            },
        ],
    }

    batch_results = [
        {
            "salary_observations": [
                {
                    "posting_id": "job-1",
                    "salary": Decimal("100"),
                    "currency": "INR",
                    "period": "yearly",
                },
                {
                    "posting_id": "job-2",
                    "salary": Decimal("200"),
                    "currency": "INR",
                    "period": "yearly",
                },
            ]
        }
    ]

    return (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    )

def test_valid_report_passes_evaluation():
    data = make_evaluation_data()

    result = evaluate_report(*data)

    assert result["passed"] is True
    assert result["failed_checks"] == 0
    assert result["score"] == 100.0

def test_unknown_insight_evidence_fails():
    data = make_evaluation_data()
    data[0]["insights"][0]["evidence_posting_ids"].append(
        "unknown-job"
    )

    result = evaluate_report(*data)

    evidence_check = next(
        check
        for check in result["checks"]
        if check["name"] == "insight_0_evidence"
    )

    assert evidence_check["passed"] is False

def test_incorrect_salary_statistics_fail():
    data = make_evaluation_data()
    data[2]["salary_statistics"]["median"] = Decimal("999")

    result = evaluate_report(*data)

    median_check = next(
        check
        for check in result["checks"]
        if check["name"] == "salary_median"
    )

    assert median_check["passed"] is False

def test_incorrect_salary_disclosure_rate_fails():
    data = make_evaluation_data()
    data[0]["salary_disclosure_rate"] = 50.0

    result = evaluate_report(*data)

    disclosure_check = next(
        check
        for check in result["checks"]
        if check["name"] == "salary_disclosure_rate"
    )

    assert disclosure_check["passed"] is False

def test_duplicate_salary_observations_are_not_double_counted():
    data = make_evaluation_data()

    data[3][0]["salary_observations"].append({
        "posting_id": "job-1",
        "salary": Decimal("100"),
        "currency": "INR",
        "period": "yearly",
    })

    result = evaluate_report(*data)

    count_check = next(
        check for check in result["checks"]
        if check["name"] == "salary_disclosed_count"
    )

    assert count_check["passed"] is True

def test_salary_observations_with_wrong_currency_are_excluded():
    data = make_evaluation_data()

    data[3][0]["salary_observations"].append({
        "posting_id": "job-1",
        "salary": Decimal("500"),
        "currency": "USD",
        "period": "yearly",
    })

    result = evaluate_report(*data)

    median_check = next(
        check for check in result["checks"]
        if check["name"] == "salary_median"
    )

    count_check = next(
        check for check in result["checks"]
        if check["name"] == "salary_disclosed_count"
    )

    assert median_check["passed"] is True
    assert count_check["passed"] is True

def test_salary_observations_with_wrong_period_are_excluded():
    data = make_evaluation_data()

    data[3][0]["salary_observations"].append({
        "posting_id": "job-1",
        "salary": Decimal("500"),
        "currency": "INR",
        "period": "monthly",
    })

    result = evaluate_report(*data)

    median_check = next(
        check for check in result["checks"]
        if check["name"] == "salary_median"
    )

    count_check = next(
        check for check in result["checks"]
        if check["name"] == "salary_disclosed_count"
    )

    assert median_check["passed"] is True
    assert count_check["passed"] is True

def test_runner_evaluates_completed_workflow_state():
    (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    ) = make_evaluation_data()

    state = {
        "final_brief": final_brief,
        "eligible_postings": eligible_postings,
        "aggregated_results": aggregated_results,
        "batch_results": batch_results,
        "execution_status": "report_completed",
    }

    result = evaluate_workflow_state(state)

    assert result["passed"] is True
    assert result["failed_checks"] == 0
    assert result["score"] == 100.0


def test_runner_rejects_incomplete_workflow_state():
    state = {
        "final_brief": {},
    }

    with pytest.raises(ValueError, match="incomplete workflow state"):
        evaluate_workflow_state(state)

def test_runner_rejects_unfinished_workflow_state():
    (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    ) = make_evaluation_data()

    state = {
        "final_brief": final_brief,
        "eligible_postings": eligible_postings,
        "aggregated_results": aggregated_results,
        "batch_results": batch_results,
        "execution_status": "aggregation_completed",
    }

    with pytest.raises(ValueError, match="before report generation"):
        evaluate_workflow_state(state)


def test_combined_runner_keeps_deterministic_and_judge_results_separate(
    monkeypatch,
):
    from evaluations import runner

    (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    ) = make_evaluation_data()

    state = {
        "request": {
            "role": "Backend Developer",
            "location": "Bengaluru",
        },
        "final_brief": final_brief,
        "eligible_postings": eligible_postings,
        "aggregated_results": aggregated_results,
        "batch_results": batch_results,
        "execution_status": "report_completed",
    }

    fake_judge_result = {
        "role_location_relevance": {
            "score": 4,
            "rationale": "The report addresses the requested role and location.",
        },
        "evidence_grounding": {
            "score": 4,
            "rationale": "The report's claims are supported by the sample.",
        },
        "hiring_outlook_consistency": {
            "score": 4,
            "rationale": "The outlook is consistent with the evidence.",
        },
        "unsupported_claims": [],
        "strengths": ["Evidence-based report"],
        "concerns": [],
        "overall_assessment": "The report is relevant and reasonably supported.",
    }

    def fake_evaluate_with_llm_judge(**kwargs):
        assert kwargs["request"] == state["request"]
        assert kwargs["final_brief"] == final_brief
        assert kwargs["eligible_postings"] == eligible_postings
        assert kwargs["deterministic_evaluation"]["passed"] is True
        return fake_judge_result

    monkeypatch.setattr(
        runner,
        "evaluate_with_llm_judge",
        fake_evaluate_with_llm_judge,
    )

    result = evaluate_workflow_with_judge(state)

    assert result["deterministic"]["score"] == 100.0
    assert result["llm_judge"] == fake_judge_result
    assert result["qualitative_passed"] is True
    assert result["overall_passed"] is True
    assert result["judge_sample_size"] == 2


def test_combined_runner_fails_when_judge_flags_unsupported_claims(
    monkeypatch,
):
    from evaluations import runner

    (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    ) = make_evaluation_data()

    state = {
        "request": {"role": "Backend Developer", "location": "Bengaluru"},
        "final_brief": final_brief,
        "eligible_postings": eligible_postings,
        "aggregated_results": aggregated_results,
        "batch_results": batch_results,
        "execution_status": "report_completed",
    }

    fake_judge_result = {
        "role_location_relevance": {
            "score": 4,
            "rationale": "The report addresses the requested role and location.",
        },
        "evidence_grounding": {
            "score": 4,
            "rationale": "Most claims are supported by the sample.",
        },
        "hiring_outlook_consistency": {
            "score": 4,
            "rationale": "The outlook is consistent with the evidence.",
        },
        "unsupported_claims": ["A claim without supporting evidence."],
        "strengths": [],
        "concerns": ["One unsupported claim"],
        "overall_assessment": "The report contains an unsupported claim.",
    }

    monkeypatch.setattr(
        runner,
        "evaluate_with_llm_judge",
        lambda **kwargs: fake_judge_result,
    )

    result = evaluate_workflow_with_judge(state)

    assert result["deterministic"]["passed"] is True
    assert result["qualitative_passed"] is False
    assert result["overall_passed"] is False


def test_combined_runner_requires_original_request():
    (
        final_brief,
        eligible_postings,
        aggregated_results,
        batch_results,
    ) = make_evaluation_data()

    state = {
        "final_brief": final_brief,
        "eligible_postings": eligible_postings,
        "aggregated_results": aggregated_results,
        "batch_results": batch_results,
        "execution_status": "report_completed",
    }

    with pytest.raises(ValueError, match="request"):
        evaluate_workflow_with_judge(state)
