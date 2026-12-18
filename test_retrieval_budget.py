import pytest

from app.services.search_planning import (
    calculate_additional_target,
)


def test_calculates_additional_target_from_relevance_rate():
    result = calculate_additional_target(
        retrieved_count=100,
        relevant_count=20,
        minimum_required=25,
    )

    assert result == 25


def test_caps_target_when_relevance_rate_is_low():
    result = calculate_additional_target(
        retrieved_count=100,
        relevant_count=12,
        minimum_required=25,
        max_additional=100,
    )

    assert result == 100


def test_uses_fallback_when_no_relevant_postings_found():
    result = calculate_additional_target(
        retrieved_count=100,
        relevant_count=0,
        minimum_required=25,
    )

    assert result == 100


def test_returns_zero_when_minimum_is_already_met():
    result = calculate_additional_target(
        retrieved_count=100,
        relevant_count=30,
        minimum_required=25,
    )

    assert result == 0


def test_uses_fallback_when_no_postings_were_retrieved():
    result = calculate_additional_target(
        retrieved_count=0,
        relevant_count=0,
        minimum_required=25,
    )

    assert result == 100


@pytest.mark.parametrize(
    ("retrieved", "relevant", "minimum", "maximum"),
    [
        (-1, 0, 25, 100),
        (10, -1, 25, 100),
        (10, 11, 25, 100),
        (10, 5, 0, 100),
        (10, 5, 25, 0),
    ],
)
def test_rejects_invalid_budget_inputs(
    retrieved,
    relevant,
    minimum,
    maximum,
):
    with pytest.raises(ValueError):
        calculate_additional_target(
            retrieved_count=retrieved,
            relevant_count=relevant,
            minimum_required=minimum,
            max_additional=maximum,
        )