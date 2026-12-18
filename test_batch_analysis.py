
from decimal import Decimal
from unittest.mock import Mock
import pytest

from app.graph.builder import analyze_batch_node
from app.schemas import (
    BatchQualitativeAnalysis,
    QualitativeInsight,
    SkillObservation,
)


def make_mock_model(qualitative_result):
    structured_model = Mock()
    structured_model.invoke.return_value = qualitative_result

    model = Mock()
    model.with_structured_output.return_value = structured_model

    return model


def make_posting(
    posting_id,
    salary_min=None,
    salary_max=None,
):
    return {
        "posting_id": posting_id,
        "title": "Python Backend Developer",
        "company": "Example Company",
        "location": "Bengaluru",
        "description": "Python, FastAPI, PostgreSQL and REST APIs.",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": "INR",
        "salary_period": "yearly",
    }


def test_analyze_batch_preserves_valid_demand_and_skill_evidence():
    qualitative_result = BatchQualitativeAnalysis(
        demand_observations=[
            QualitativeInsight(
                claim="Python backend roles require API development.",
                confidence="high",
                evidence_posting_ids=["job-1", "job-2"],
                explanation="Both postings mention backend API development.",
            )
        ],
        skills=[
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["job-1", "job-2"],
            ),
            SkillObservation(
                skill="FastAPI",
                evidence_posting_ids=["job-1"],
            ),
        ],
        limitations=[],
    )

    model = make_mock_model(qualitative_result)

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [
            [
                make_posting(
                    "job-1",
                    Decimal("800000"),
                    Decimal("1200000"),
                ),
                make_posting(
                    "job-2",
                    Decimal("1000000"),
                    Decimal("1400000"),
                ),
            ]
        ],
        "current_batch_index": 0,
        "batch_results": [],
    }

    result = analyze_batch_node(state, model)

    batch_result = result["batch_results"][0]

    assert batch_result["batch_number"] == 1
    assert batch_result["analyzed_posting_count"] == 2

    assert batch_result["demand_observations"][0][
        "evidence_posting_ids"
    ] == ["job-1", "job-2"]

    assert batch_result["skills"] == ["FastAPI", "Python"]

    assert batch_result["skill_observations"] == [
        {
            "skill": "Python",
            "evidence_posting_ids": ["job-1", "job-2"],
        },
        {
            "skill": "FastAPI",
            "evidence_posting_ids": ["job-1"],
        },
    ]


    salary = batch_result["salary_statistics"]

    assert Decimal(salary["median"]) == Decimal("1100000")
    assert Decimal(salary["lower_quartile"]) == Decimal("1050000")
    assert Decimal(salary["upper_quartile"]) == Decimal("1150000")
    assert salary["disclosed_salary_count"] == 2
    assert salary["currency"] == "INR"
    assert salary["period"] == "yearly"


    assert result["current_batch_index"] == 1
    assert result["execution_status"] == "batch_analysis_completed"

    model.with_structured_output.assert_called_once_with(
        BatchQualitativeAnalysis
    )

    assert result["batch_results"][0]["salary_observations"] == [
    {
        "posting_id": "job-1",
        "salary": "1000000",
        "currency": "INR",
        "period": "yearly",
    },
    {
        "posting_id": "job-2",
        "salary": "1200000",
        "currency": "INR",
        "period": "yearly",
    },
]


def test_analyze_batch_discards_invalid_evidence_ids():
    qualitative_result = BatchQualitativeAnalysis(
        demand_observations=[
            QualitativeInsight(
                claim="Python is frequently requested.",
                confidence="high",
                evidence_posting_ids=["job-1", "fake-job"],
                explanation="Evidence supplied by the model.",
            )
        ],
        skills=[
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["job-1", "fake-job"],
            ),
            SkillObservation(
                skill="Rust",
                evidence_posting_ids=["fake-job"],
            ),
        ],
        limitations=[],
    )

    model = make_mock_model(qualitative_result)

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [[make_posting("job-1")]],
        "current_batch_index": 0,
        "batch_results": [],
    }

    result = analyze_batch_node(state, model)
    batch_result = result["batch_results"][0]

    assert batch_result["demand_observations"][0][
        "evidence_posting_ids"
    ] == ["job-1"]

    assert batch_result["skill_observations"] == [
        {
            "skill": "Python",
            "evidence_posting_ids": ["job-1"],
        }
    ]

    assert batch_result["skills"] == ["Python"]
    assert batch_result["evidence_posting_ids"] == ["job-1"]

    assert any(
        "without valid evidence" in limitation
        for limitation in batch_result["limitations"]
    )


def test_analyze_batch_handles_empty_demand_observations():
    qualitative_result = BatchQualitativeAnalysis(
        demand_observations=[],
        skills=[
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["job-1"],
            )
        ],
        limitations=[],
    )

    model = make_mock_model(qualitative_result)

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [[make_posting("job-1")]],
        "current_batch_index": 0,
        "batch_results": [],
    }

    result = analyze_batch_node(state, model)
    batch_result = result["batch_results"][0]

    assert batch_result["demand_observations"] == []
    assert batch_result["skills"] == ["Python"]
    assert batch_result["skill_observations"] == [
        {
            "skill": "Python",
            "evidence_posting_ids": ["job-1"],
        }
    ]
    assert batch_result["evidence_posting_ids"] == ["job-1"]
    assert batch_result["analyzed_posting_count"] == 1



@pytest.mark.parametrize("batch_index", [1, 5, -1, -2])
def test_analyze_batch_rejects_invalid_batch_index(batch_index):
    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [
            [make_posting("job-1")]
        ],
        "current_batch_index": batch_index,
        "batch_results": [],
    }

    model = Mock()

    with pytest.raises(
        ValueError,
        match="Current batch index is out of range",
    ):
        analyze_batch_node(state, model)

    model.with_structured_output.assert_not_called()



def test_analyze_batch_propagates_structured_output_failure():
    model = Mock()
    structured_model = Mock()

    model.with_structured_output.return_value = structured_model
    structured_model.invoke.side_effect = RuntimeError(
        "Gemini structured output failed"
    )

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [
            [make_posting("job-1")]
        ],
        "current_batch_index": 0,
        "batch_results": [],
    }

    with pytest.raises(
        RuntimeError,
        match="Gemini structured output failed",
    ):
        analyze_batch_node(state, model)

    structured_model.invoke.assert_called_once()


def test_analyze_batch_handles_missing_salary_information():
    qualitative_result = BatchQualitativeAnalysis(
        demand_observations=[],
        skills=[
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["job-1"],
            )
        ],
        limitations=[],
    )

    model = make_mock_model(qualitative_result)

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [
            [make_posting("job-1")]
        ],
        "current_batch_index": 0,
        "batch_results": [],
    }

    result = analyze_batch_node(state, model)
    batch_result = result["batch_results"][0]
    salary = batch_result["salary_statistics"]

    assert salary["median"] is None
    assert salary["lower_quartile"] is None
    assert salary["upper_quartile"] is None
    assert salary["disclosed_salary_count"] == 0

    assert any(
        "no usable disclosed salary" in limitation
        for limitation in batch_result["limitations"]
    )

    assert batch_result["skills"] == ["Python"]


def test_analyze_batch_preserves_previous_batch_results():
    qualitative_result = BatchQualitativeAnalysis(
        demand_observations=[],
        skills=[
            SkillObservation(
                skill="Python",
                evidence_posting_ids=["job-2"],
            )
        ],
        limitations=[],
    )

    model = make_mock_model(qualitative_result)

    previous_result = {
        "batch_number": 1,
        "analyzed_posting_count": 1,
    }

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "analysis_batches": [
            [make_posting("job-1")],
            [make_posting("job-2")],
        ],
        "current_batch_index": 1,
        "batch_results": [previous_result],
    }

    result = analyze_batch_node(state, model)

    assert len(result["batch_results"]) == 2
    assert result["batch_results"][0] == previous_result
    assert result["batch_results"][1]["batch_number"] == 2
    assert result["batch_results"][1]["skills"] == ["Python"]
    assert result["current_batch_index"] == 2
