import json

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.graph.message import add_messages
from langgraph.types import Command

from app.graph.builder import (
    broaden_search_node,
    build_graph,
    collect_postings_node,
)

def test_clear_request_skips_clarification():

    graph = build_graph()

    initial_state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bangalore",
            "seniority": "Mid-level",
            "currency": "INR",
        }
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "clear-request-001"
            }
        },
    )

    assert result["execution_status"] == "search_plan_ready"

    assert result["needs_clarification"] is False

    assert result["search_plan"]["location"] == "Bangalore"


def test_ambiguous_request_pauses_and_resumes():

    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "ambiguous-request-001"
        }
    }

    initial_state = {
        "request": {
            "role": "Engineer",
            "location": "Texas",
            "currency": "USD",
        }
    }

    paused_result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" in paused_result

    resumed_result = graph.invoke(
        Command(
            resume={
                "role": "Software Engineer"
            }
        ),
        config=config,
    )

    assert resumed_result["execution_status"] == "search_plan_ready"

    assert (
        resumed_result["request"]["role"]
        == "Software Engineer"
    )

    assert (
        resumed_result["search_plan"]["location"]
        == "Texas"
    )


def test_missing_location_requires_clarification():
    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "missing-location-test"
        }
    }

    result = graph.invoke(
        {
            "request": {
                "role": "Python Developer"
            }
        },
        config=config,
    )

    assert result["needs_clarification"] is True
    assert result["execution_status"] == "clarification_required"

    question_ids = [
        question["question_id"]
        for question in result["clarification_questions"]
    ]

    assert "location" in question_ids


def test_missing_role_requires_clarification():
    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "missing-role-test"
        }
    }

    result = graph.invoke(
        {
            "request": {
                "location": "Bengaluru"
            }
        },
        config=config,
    )

    assert result["needs_clarification"] is True
    assert result["execution_status"] == "clarification_required"

    question_ids = [
        question["question_id"]
        for question in result["clarification_questions"]
    ]

    assert "role" in question_ids

def test_collect_postings_preserves_data_and_compacts_tool_message():
    posting = {
        "posting_id": "job-101",
        "title": "Python Developer",
        "description": "Full job description that must remain in graph state.",
    }

    tool_message = ToolMessage(
        name="search_jobs",
        tool_call_id="call-101",
        id="message-101",
        content={
            "query": "Python Developer",
            "location": "Bangalore",
            "target_postings": 100,
            "date_range_days": 30,
            "total_available": 500,
            "returned_count": 1,
            "pages_fetched": 1,
            "excluded_old": 0,
            "excluded_undated": 0,
            "target_met": False,
            "postings": [posting],
        },
    )

    result = collect_postings_node({
        "postings": [],
        "seen_posting_ids": [],
        "warnings": [],
        "messages": [tool_message],
    })

    # Full posting data must remain available.
    assert result["postings"] == [posting]
    assert result["postings"][0]["description"] == posting["description"]

    # The conversation history must contain a compact summary.
    compacted = result["messages"][0]
    summary = json.loads(compacted.content)

    assert "postings" not in summary
    assert summary["returned_count"] == 1
    assert summary["status"] == "search_completed"

    # Tool message identity must be preserved.
    assert compacted.id == "message-101"
    assert compacted.tool_call_id == "call-101"

def test_collect_postings_compacts_tool_message_without_id():
    tool_message = ToolMessage(
        name="search_jobs",
        tool_call_id="call-without-message-id",
        content=json.dumps({
            "query": "Python Developer",
            "location": "Bangalore",
            "postings": [
                {
                    "posting_id": "job-102",
                    "title": "Python Developer",
                    "description": "Job description",
                }
            ],
        }),
    )

    result = collect_postings_node({
        "postings": [],
        "seen_posting_ids": [],
        "warnings": [],
        "messages": [tool_message],
    })

    assert len(result["messages"]) == 1

    summary = json.loads(result["messages"][0].content)

    assert "postings" not in summary
    assert summary["status"] == "search_completed"
    assert result["postings"][0]["posting_id"] == "job-102"

def test_broaden_search_clears_old_message_history():
    old_messages = [
        HumanMessage(content="Initial search request"),
        AIMessage(content="Previous model response"),
        ToolMessage(
            name="search_jobs",
            tool_call_id="old-call-1",
            content="Large previous search result",
        ),
    ]

    state = {
        "search_plan": {
            "role": "Python Developer",
            "location": "Bengaluru",
            "search_titles": ["Python Developer"],
            "target_postings": 100,
            "date_range_days": 30,
        },
        "search_attempt": 0,
        "relevance_metrics": {
            "retrieved_count": 100,
            "eligible_count": 10,
        },
        "messages": old_messages,
        "postings": [
            {"posting_id": "job-101", "description": "Keep this posting"}
        ],
    }

    update = broaden_search_node(state)

    merged_messages = add_messages(
        old_messages,
        update["messages"],
    )

    assert len(merged_messages) == 1
    assert isinstance(merged_messages[0], HumanMessage)
    assert "search attempt 1" in merged_messages[0].content.lower()

    # Clearing conversation history must not delete retrieved data.
    assert state["postings"][0]["posting_id"] == "job-101"