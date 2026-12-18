
from app.graph.builder import aggregate_results_node


def test_aggregation_node_passes_batch_results_to_service(monkeypatch):
    captured = {}

    expected_result = {
        "demand_observations": [],
        "skill_observations": [],
        "salary_statistics": {},
        "limitations": [],
        "analyzed_posting_count": 3,
    }

    def fake_aggregate_batch_results(
        batch_results,
        total_sample_size,
        currency,
        period,
    ):
        captured["batch_results"] = batch_results
        captured["total_sample_size"] = total_sample_size
        captured["currency"] = currency
        captured["period"] = period

        return expected_result

    monkeypatch.setattr(
        "app.graph.builder.aggregate_batch_results",
        fake_aggregate_batch_results,
    )

    batch_results = [
        {"batch_number": 1},
        {"batch_number": 2},
    ]

    state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "batch_results": batch_results,
        "eligible_postings": [
            {"posting_id": "job-1"},
            {"posting_id": "job-2"},
            {"posting_id": "job-3"},
        ],
    }

    result = aggregate_results_node(state)

    assert captured["batch_results"] == batch_results
    assert captured["total_sample_size"] == 3
    assert captured["currency"] == "INR"
    assert captured["period"] == "yearly"

    assert result["aggregated_results"] == expected_result
    assert result["execution_status"] == "aggregation_completed"


def test_aggregation_node_handles_empty_results(monkeypatch):
    captured = {}

    expected_result = {
        "demand_observations": [],
        "skill_observations": [],
        "salary_statistics": {},
        "limitations": [],
        "analyzed_posting_count": 0,
    }

    def fake_aggregate_batch_results(
        batch_results,
        total_sample_size,
        currency,
        period,
    ):
        captured["batch_results"] = batch_results
        captured["total_sample_size"] = total_sample_size

        return expected_result

    monkeypatch.setattr(
        "app.graph.builder.aggregate_batch_results",
        fake_aggregate_batch_results,
    )

    state = {
        "request": {
            "role": "Python Developer",
            "location": "Bengaluru",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "batch_results": [],
        "eligible_postings": [],
    }

    result = aggregate_results_node(state)

    assert captured["batch_results"] == []
    assert captured["total_sample_size"] == 0

    assert result["aggregated_results"] == expected_result
    assert result["execution_status"] == "aggregation_completed"
