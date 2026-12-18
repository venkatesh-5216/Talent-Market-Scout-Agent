from langchain_core.messages import HumanMessage
from app.graph.builder import (
    route_after_relevance,
    broaden_search_node,
)
from types import SimpleNamespace


def test_sufficient_postings_do_not_trigger_retry(monkeypatch):
    state = {
        "retrieval_metadata": {"sufficient": True},
        "search_attempt": 0,
    }

    assert route_after_relevance(state) == "continue"


def test_insufficient_postings_trigger_first_retry(monkeypatch):
    state = {
        "retrieval_metadata": {"sufficient": False},
        "search_attempt": 0,
    }

    assert route_after_relevance(state) == "retry"


def test_insufficient_postings_trigger_second_retry():
    state = {
        "retrieval_metadata": {"sufficient": False},
        "search_attempt": 1,
    }

    assert route_after_relevance(state) == "retry"


def test_retry_stops_after_maximum_attempts():
    state = {
        "retrieval_metadata": {"sufficient": False},
        "search_attempt": 2,
    }

    assert route_after_relevance(state) == "continue"


def test_broaden_search_preserves_previous_postings():
    state = {
        "search_plan": {
            "search_titles": ["Python Backend Developer"],
            "location": "Bengaluru",
            "date_range_days": 30,
            "target_postings": 100,
        },
        "search_attempt": 0,
        "tool_call_count": 3,
        "postings": [{"posting_id": "101"}],
        "seen_posting_ids": ["101"],
    }

    result = broaden_search_node(state)

    assert result["search_attempt"] == 1
    assert result["tool_call_count"] == 0
    assert "Python Backend Engineer" in result["search_plan"]["search_titles"]

    # The node must not overwrite accumulated results.
    assert "postings" not in result
    assert "seen_posting_ids" not in result

    # A new instruction must be appended to message history.
        # The old conversation must be cleared before the retry prompt.
    assert len(result["messages"]) == 2
    assert result["messages"][0].id == "__remove_all__"
    assert isinstance(result["messages"][1], HumanMessage)
    assert "search attempt 1" in result["messages"][1].content.lower()


def test_broaden_search_calculates_additional_target(monkeypatch):
    monkeypatch.setattr(
        "app.graph.builder.get_settings",
        lambda: SimpleNamespace(
            MAX_SEARCH_RETRIES=2,
            MIN_RELEVANT_POSTINGS=25,
            DEFAULT_TARGET_POSTINGS=100,
        ),
    )

    state = {
        "search_plan": {
            "search_titles": ["Python Backend Developer"],
            "location": "Bengaluru",
            "date_range_days": 30,
            "target_postings": 100,
        },
        "search_attempt": 0,
        "tool_call_count": 2,
        "relevance_metrics": {
            "retrieved_count": 100,
            "eligible_count": 20,
        },
    }

    result = broaden_search_node(state)

    assert result["search_plan"]["target_postings"] == 25
    assert result["retrieval_metadata"]["additional_target"] == 25
    assert result["search_attempt"] == 1
    assert result["tool_call_count"] == 0

def test_broaden_search_uses_maximum_target_when_no_postings_are_relevant(
    monkeypatch,
):
    monkeypatch.setattr(
        "app.graph.builder.get_settings",
        lambda: SimpleNamespace(
            MAX_SEARCH_RETRIES=2,
            MIN_RELEVANT_POSTINGS=25,
            DEFAULT_TARGET_POSTINGS=100,
        ),
    )

    state = {
        "search_plan": {
            "search_titles": ["Python Backend Developer"],
            "location": "Bengaluru",
            "date_range_days": 30,
            "target_postings": 100,
        },
        "search_attempt": 0,
        "tool_call_count": 1,
        "relevance_metrics": {
            "retrieved_count": 100,
            "eligible_count": 0,
        },
    }

    result = broaden_search_node(state)

    assert result["search_plan"]["target_postings"] == 100
    assert result["retrieval_metadata"]["additional_target"] == 100