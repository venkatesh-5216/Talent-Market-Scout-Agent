
import pytest

from app.services.search_planning import broaden_search_plan


def test_first_retry_adds_title_variations():
    plan = {
        "search_titles": ["Python Backend Developer"],
        "location": "Bengaluru",
        "date_range_days": 30,
        "target_postings": 100,
        "seniority": "Mid-level",
        "work_mode": "any",
    }

    result = broaden_search_plan(plan, 1)

    assert "Python Backend Developer" in result["search_titles"]
    assert "Python Backend Engineer" in result["search_titles"]
    assert result["date_range_days"] == 60


def test_second_retry_expands_date_window():
    plan = {
        "search_titles": ["Python Backend Developer"],
        "location": "Bengaluru",
        "date_range_days": 60,
        "target_postings": 100,
        "seniority": "Mid-level",
        "work_mode": "any",
    }

    result = broaden_search_plan(plan, 2)

    assert result["date_range_days"] == 90
    assert "Python Backend Developer" in result["search_titles"]


def test_existing_titles_are_not_duplicated():
    plan = {
        "search_titles": [
            "Python Backend Developer",
            "Python Backend Engineer",
        ],
        "location": "Bengaluru",
        "date_range_days": 30,
        "target_postings": 100,
        "seniority": None,
        "work_mode": "any",
    }

    result = broaden_search_plan(plan, 1)

    assert len(result["search_titles"]) == len(
        set(result["search_titles"])
    )


def test_search_market_is_preserved():
    plan = {
        "search_titles": ["Python Backend Developer"],
        "location": "Bengaluru",
        "date_range_days": 30,
        "target_postings": 100,
        "seniority": "Mid-level",
        "work_mode": "hybrid",
    }

    result = broaden_search_plan(plan, 1)

    assert result["location"] == "Bengaluru"
    assert result["seniority"] == "Mid-level"
    assert result["work_mode"] == "hybrid"
    assert result["target_postings"] == 100


@pytest.mark.parametrize("attempt", [0, 3, -1])
def test_invalid_retry_number_is_rejected(attempt):
    plan = {
        "search_titles": ["Python Backend Developer"],
        "location": "Bengaluru",
        "date_range_days": 30,
        "target_postings": 100,
    }

    with pytest.raises(ValueError):
        broaden_search_plan(plan, attempt)
