
from app.services.relevance import (
    evaluate_posting,
    evaluate_postings,
    location_matches,
)


def test_backend_engineer_matches_python_backend_developer():
    posting = {
        "posting_id": "1",
        "title": "Senior Python Backend Engineer",
        "description": "Build Python APIs and backend services.",
        "location": "Bengaluru, India",
    }

    result = evaluate_posting(
        posting,
        "Python Backend Developer",
        "Bengaluru",
    )

    assert result["eligible"] is True


def test_wrong_location_is_rejected():
    posting = {
        "posting_id": "2",
        "title": "Python Backend Developer",
        "description": "Build backend services using Python.",
        "location": "Hyderabad, India",
    }

    result = evaluate_posting(
        posting,
        "Python Backend Developer",
        "Bengaluru",
    )

    assert result["eligible"] is False
    assert any("Location" in reason for reason in result["reasons"])


def test_unrelated_role_is_rejected():
    posting = {
        "posting_id": "3",
        "title": "Java Full Stack Developer",
        "description": "Build applications using Java and React.",
        "location": "Bengaluru, India",
    }

    result = evaluate_posting(
        posting,
        "Python Backend Developer",
        "Bengaluru",
    )

    assert result["eligible"] is False


def test_bangalore_and_bengaluru_are_equivalent():
    assert location_matches(
        "Bangalore, India",
        "Bengaluru",
    )


def test_evaluate_postings_returns_metrics():
    postings = [
        {
            "posting_id": "1",
            "title": "Python Backend Developer",
            "description": "Python API development.",
            "location": "Bengaluru, India",
        },
        {
            "posting_id": "2",
            "title": "Java Developer",
            "description": "Java application development.",
            "location": "Bengaluru, India",
        },
        {
            "posting_id": "3",
            "title": "Python Backend Engineer",
            "description": "Python services.",
            "location": "Hyderabad, India",
        },
    ]

    result = evaluate_postings(
        postings,
        "Python Backend Developer",
        "Bengaluru",
    )

    assert result["relevance_metrics"]["retrieved_count"] == 3
    assert result["relevance_metrics"]["eligible_count"] == 1
    assert result["relevance_metrics"]["rejected_count"] == 2
    assert result["relevance_metrics"]["relevance_rate"] == 0.333

