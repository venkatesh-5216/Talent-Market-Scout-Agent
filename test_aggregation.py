
from app.services.aggregation import aggregate_skill_observations
from decimal import Decimal

from app.services.aggregation import aggregate_salary_observations,aggregate_demand_observations,aggregate_batch_results

def test_aggregate_skill_observations_merges_duplicate_skills():
    batch_results = [
        {
            "skill_observations": [
                {
                    "skill": "Python",
                    "evidence_posting_ids": ["job-1", "job-2"],
                },
                {
                    "skill": "FastAPI",
                    "evidence_posting_ids": ["job-1"],
                },
            ]
        },
        {
            "skill_observations": [
                {
                    "skill": "PYTHON",
                    "evidence_posting_ids": ["job-2", "job-3"],
                },
                {
                    "skill": "FastAPI",
                    "evidence_posting_ids": ["job-4"],
                },
            ]
        },
    ]

    result = aggregate_skill_observations(batch_results)

    skills = {item.skill: item.evidence_posting_ids for item in result}

    assert skills["python"] == ["job-1", "job-2", "job-3"]
    assert skills["fastapi"] == ["job-1", "job-4"]


def test_aggregate_skill_observations_handles_empty_batches():
    assert aggregate_skill_observations([]) == []


def test_aggregate_skill_observations_ignores_empty_skill_names():
    batch_results = [
        {
            "skill_observations": [
                {
                    "skill": " ",
                    "evidence_posting_ids": ["job-1"],
                }
            ]
        }
    ]

    assert aggregate_skill_observations(batch_results) == []

def test_aggregate_salary_observations_calculates_market_statistics():
    batch_results = [
        {
            "salary_observations": [
                {
                    "posting_id": "job-1",
                    "salary": Decimal("1000000"),
                    "currency": "INR",
                    "period": "yearly",
                },
                {
                    "posting_id": "job-2",
                    "salary": Decimal("1200000"),
                    "currency": "INR",
                    "period": "yearly",
                },
            ]
        },
        {
            "salary_observations": [
                {
                    "posting_id": "job-3",
                    "salary": Decimal("1400000"),
                    "currency": "INR",
                    "period": "yearly",
                },
                {
                    "posting_id": "job-4",
                    "salary": Decimal("1600000"),
                    "currency": "INR",
                    "period": "yearly",
                },
            ]
        },
    ]

    result = aggregate_salary_observations(
        batch_results,
        currency="INR",
        period="yearly",
    )

    assert result.median == Decimal("1300000")
    assert result.lower_quartile == Decimal("1150000")
    assert result.upper_quartile == Decimal("1450000")
    assert result.disclosed_salary_count == 4

def test_aggregate_salary_observations_deduplicates_postings():
    batch_results = [
        {
            "salary_observations": [
                {
                    "posting_id": "job-1",
                    "salary": Decimal("1000000"),
                    "currency": "INR",
                    "period": "yearly",
                }
            ]
        },
        {
            "salary_observations": [
                {
                    "posting_id": "job-1",
                    "salary": Decimal("1000000"),
                    "currency": "INR",
                    "period": "yearly",
                }
            ]
        },
    ]

    result = aggregate_salary_observations(
        batch_results,
        currency="INR",
        period="yearly",
    )

    assert result.median == Decimal("1000000")
    assert result.disclosed_salary_count == 1

def test_aggregate_salary_observations_returns_none_without_matching_salaries():
    result = aggregate_salary_observations(
        batch_results=[],
        currency="INR",
        period="yearly",
    )

    assert result.median is None
    assert result.lower_quartile is None
    assert result.upper_quartile is None
    assert result.disclosed_salary_count == 0

def test_aggregate_demand_observations_merges_identical_claims():
    batch_results = [
        {
            "demand_observations": [
                {
                    "claim": "Python backend roles show strong demand",
                    "confidence": "high",
                    "explanation": "Multiple postings require Python.",
                    "evidence_posting_ids": ["job-1", "job-2"],
                }
            ]
        },
        {
            "demand_observations": [
                {
                    "claim": "Python backend roles show strong demand",
                    "confidence": "high",
                    "explanation": "Multiple postings require Python.",
                    "evidence_posting_ids": ["job-2", "job-3"],
                }
            ]
        },
    ]

    result = aggregate_demand_observations(
        batch_results,
        total_sample_size=10,
    )

    assert len(result) == 1
    assert result[0].posting_count == 3
    assert result[0].sample_size == 10
    assert result[0].evidence_posting_ids == [
        "job-1", "job-2", "job-3"
    ]


def test_aggregate_demand_observations_keeps_distinct_claims():
    batch_results = [
        {
            "demand_observations": [
                {
                    "claim": "Strong Python demand",
                    "confidence": "high",
                    "explanation": "Python appears frequently.",
                    "evidence_posting_ids": ["job-1"],
                },
                {
                    "claim": "Strong FastAPI demand",
                    "confidence": "medium",
                    "explanation": "FastAPI appears frequently.",
                    "evidence_posting_ids": ["job-2"],
                },
            ]
        }
    ]

    result = aggregate_demand_observations(
        batch_results,
        total_sample_size=5,
    )

    assert len(result) == 2
    assert {item.claim for item in result} == {
        "Strong Python demand",
        "Strong FastAPI demand",
    }


def test_aggregate_demand_observations_handles_empty_batches():
    result = aggregate_demand_observations(
        batch_results=[],
        total_sample_size=0,
    )

    assert result == []

def test_aggregate_batch_results_combines_all_analysis_dimensions():
    batch_results = [
        {
            "demand_observations": [
                {
                    "claim": "Strong Python demand",
                    "confidence": "high",
                    "explanation": "Python appears frequently.",
                    "evidence_posting_ids": ["job-1"],
                }
            ],
            "skill_observations": [
                {
                    "skill": "Python",
                    "evidence_posting_ids": ["job-1"],
                }
            ],
            "salary_observations": [
                {
                    "posting_id": "job-1",
                    "salary": Decimal("1000000"),
                    "currency": "INR",
                    "period": "yearly",
                }
            ],
            "limitations": ["Some postings did not disclose salary."],
        }
    ]

    result = aggregate_batch_results(
        batch_results=batch_results,
        total_sample_size=1,
        currency="INR",
        period="yearly",
    )

    assert result["analyzed_posting_count"] == 1
    assert len(result["demand_observations"]) == 1
    assert result["skill_observations"][0].skill == "python"
    assert result["salary_statistics"].median == Decimal("1000000")
    assert result["limitations"] == [
        "Some postings did not disclose salary."
    ]

def test_aggregate_skill_observations_merges_postgres_aliases():
    batch_results = [
        {
            "skill_observations": [
                {
                    "skill": "Postgres",
                    "evidence_posting_ids": ["job-1", "job-2"],
                },
            ]
        },
        {
            "skill_observations": [
                {
                    "skill": "PostgreSQL",
                    "evidence_posting_ids": ["job-3"],
                },
            ]
        },
    ]

    result = aggregate_skill_observations(batch_results)

    assert len(result) == 1
    assert result[0].skill == "PostgreSQL"
    assert result[0].evidence_posting_ids == [
        "job-1", "job-2", "job-3"
    ]

def test_aggregate_demand_observations_keeps_highest_confidence():
    batch_results = [
        {
            "demand_observations": [
                {
                    "claim": "Strong Python demand",
                    "confidence": "low",
                    "explanation": "Python appears frequently.",
                    "evidence_posting_ids": ["job-1"],
                }
            ]
        },
        {
            "demand_observations": [
                {
                    "claim": "Strong Python demand",
                    "confidence": "high",
                    "explanation": "Python appears frequently.",
                    "evidence_posting_ids": ["job-2"],
                }
            ]
        },
    ]

    result = aggregate_demand_observations(
        batch_results,
        total_sample_size=2,
    )

    assert len(result) == 1
    assert result[0].confidence == "high"
    assert result[0].posting_count == 2