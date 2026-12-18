
import json
from datetime import date
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

import app.graph.builder as builder

from app.schemas.analysis import (
    BatchQualitativeAnalysis,
    QualitativeInsight,
    SkillObservation,
)
from app.schemas.reports import BriefNarrative


def create_mock_postings(count: int = 30) -> list[dict]:
    """Create realistic postings for the requested market."""

    return [
        {
            "posting_id": f"job-{index:03d}",
            "title": "Python Backend Developer",
            "company": f"Company {index}",
            "location": "Bengaluru, Karnataka",
            "description": (
                "Develop backend services using Python, FastAPI, "
                "PostgreSQL, REST APIs, and Docker."
            ),
            "source_url": f"https://example.com/jobs/{index}",
            "source_name": "Mock Job Board",
            "posted_at": date(2026, 12, 10).isoformat(),
            "salary_min": 800000,
            "salary_max": 1200000,
            "salary_currency": "INR",
            "salary_period": "yearly",
        }
        for index in range(1, count + 1)
    ]


class FakeStructuredModel:
    """Return schema-valid deterministic responses."""

    def __init__(self, schema):
        self.schema = schema

    def invoke(self, prompt):
        if self.schema is BatchQualitativeAnalysis:
            postings_json = prompt.split(
                "Job postings:\n", 1
            )[1]

            postings, _ = json.JSONDecoder().raw_decode(
                postings_json.lstrip()
            )

            evidence_ids = [
                posting["posting_id"]
                for posting in postings
            ]

            first_posting_id = evidence_ids[0]
            return BatchQualitativeAnalysis(
                demand_observations=[
                    QualitativeInsight(
                        claim=(
                            "Python backend development "
                            "is represented in the retrieved sample."
                        ),
                        confidence="medium",
                        evidence_posting_ids=[first_posting_id],
                        explanation=(
                            "The evidence includes a Python "
                            "Backend Developer posting."
                        ),
                    )
                ],
                skills=[
                    SkillObservation(
                        skill="FastAPI",
                        evidence_posting_ids=[first_posting_id],
                    ),
                    SkillObservation(
                        skill="PostgreSQL",
                        evidence_posting_ids=[first_posting_id],
                    ),
                ],
                limitations=[],
            )

        if self.schema is BriefNarrative:
            return BriefNarrative(
                summary=(
                    "The retrieved sample contains Python backend "
                    "developer opportunities in Bengaluru. "
                    "FastAPI and PostgreSQL appear in the supplied "
                    "posting evidence."
                ),
                hiring_outlook="Competitive",
                hiring_outlook_reason=(
                    "The available sample confirms relevant "
                    "opportunities, but it does not establish "
                    "the full market supply or hiring difficulty."
                ),
            )

        raise AssertionError(
            f"Unexpected structured-output schema: {self.schema}"
        )


class FakeGeminiModel:
    """Simulate Gemini tool calling and structured output."""

    def __init__(self):
        self.invoke_count = 0
        self.structured_schemas = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.invoke_count += 1

        if self.invoke_count == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "query": "Python Backend Developer",
                            "location": "Bengaluru",
                            "results_per_page": 50,
                            "page": 1,
                            "target_postings": 100,
                            "date_range_days": 30,
                        },
                        "id": "mock-search-call-001",
                        "type": "tool_call",
                    }
                ],
            )

        return AIMessage(
            content="Job search completed."
        )

    def with_structured_output(self, schema):
        self.structured_schemas.append(schema)
        return FakeStructuredModel(schema)

class RetryingFakeGeminiModel(FakeGeminiModel):
    """Simulate three search attempts with two retries."""

    def __init__(self):
        super().__init__()
        self.invocation_messages = []

    def invoke(self, messages):
        self.invoke_count += 1
        self.invocation_messages.append(messages)

        if self.invoke_count in (1, 3, 5):
            attempt = (self.invoke_count + 1) // 2

            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "query": "Python Backend Developer",
                            "location": "Bengaluru",
                            "results_per_page": 50,
                            "page": 1,
                            "target_postings": 100,
                            "date_range_days": 30 * attempt,
                        },
                        "id": f"mock-retry-call-{attempt}",
                        "type": "tool_call",
                    }
                ],
            )

        return AIMessage(content="Search attempt completed.")


@pytest.fixture
def fake_settings():
    return SimpleNamespace(
        DEFAULT_TARGET_POSTINGS=100,
        MIN_RELEVANT_POSTINGS=25,
        MAX_SEARCH_RETRIES=2,
        ANALYSIS_BATCH_SIZE=50,
        GEMINI_MODEL="fake-gemini",
        GEMINI_API_KEY="fake-key",
    )


def test_full_market_scout_workflow(monkeypatch, fake_settings):
    """Exercise the complete graph without external API calls."""

    postings = create_mock_postings(30)
    fake_model = FakeGeminiModel()

    # Mock the settings used by the graph and its nodes.
    monkeypatch.setattr(
        builder,
        "get_settings",
        lambda: fake_settings,
    )

    # Mock Gemini construction.
    monkeypatch.setattr(
        builder,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: fake_model,
    )

    # Replace the external search tool with a real LangChain tool
    # that returns deterministic mock postings.
    @tool("search_jobs")
    def fake_search_jobs(
        query: str,
        location: str,
        results_per_page: int = 50,
        page: int = 1,
        target_postings: int = 100,
        date_range_days: int = 30,
    ) -> dict:
        """Return deterministic mock job postings for integration testing."""
        return {
            "query": query,
            "location": location,
            "target_postings": target_postings,
            "date_range_days": date_range_days,
            "total_available": len(postings),
            "returned_count": len(postings),
            "pages_fetched": 1,
            "excluded_old": 0,
            "excluded_undated": 0,
            "target_met": False,
            "postings": postings,
        }

    # Important: replace the tool before building the graph.
    monkeypatch.setattr(
        builder,
        "search_jobs",
        fake_search_jobs,
    )

    graph = builder.build_graph(
        enable_retrieval=True,
    )

    initial_state = {
        "request": {
            "role": "Python Backend Developer",
            "location": "Bengaluru",
            "seniority": "mid",
            "work_mode": "any",
            "currency": "INR",
            "salary_period": "yearly",
        }
    }

    result = graph.invoke(
        initial_state,
        config={
            "configurable": {
                "thread_id": "full-workflow-integration-test",
            }
        },
    )

    # --------------------------------------------------
    # Verify retrieval and tool execution
    # --------------------------------------------------

    assert fake_model.invoke_count == 2
    assert len(result["postings"]) == 30
    assert result["tool_call_count"] == 1

    # --------------------------------------------------
    # Verify relevance evaluation
    # --------------------------------------------------

    assert result["relevance_metrics"]["retrieved_count"] == 30
    assert result["relevance_metrics"]["eligible_count"] == 30
    assert result["relevance_metrics"]["rejected_count"] == 0

    assert result["retrieval_metadata"]["sufficient"] is True
    assert result["search_attempt"] == 0

    # --------------------------------------------------
    # Verify batch analysis
    # --------------------------------------------------

    assert len(result["analysis_batches"]) == 1
    assert len(result["batch_results"]) == 1
    assert result["current_batch_index"] == 1

    # --------------------------------------------------
    # Verify aggregation and report generation
    # --------------------------------------------------

    assert result["aggregated_results"]["analyzed_posting_count"] == 30

    assert result["final_brief"] is not None
    assert result["markdown_report"]

    assert result["final_brief"]["recommendations"]["suggested_job_title"] == (
        "Python Backend Developer"
    )

    assert result["final_brief"]["recommendations"]["top_skills"] == [
        "fastapi",
        "PostgreSQL",
    ]
    assert result["final_brief"]["salary_disclosure_rate"] == 100.0

    assert result["final_brief"]["recommendations"]["salary_band"]["evidence_count"] == 30
    assert result["final_brief"]["hiring_outlook"] == "Competitive"

    assert result["final_brief"]["run_notes"]["postings_analyzed"] == 30

    assert result["execution_status"] == "report_completed"

    assert "# " in result["markdown_report"]

    # Both structured-output operations should have executed.
    assert fake_model.structured_schemas == [
        BatchQualitativeAnalysis,
        BriefNarrative,
    ]

def test_full_workflow_exhausts_two_retries_and_preserves_postings(
    monkeypatch,
    fake_settings,
):
    """Verify the complete retry workflow without external APIs."""

    fake_model = RetryingFakeGeminiModel()

    monkeypatch.setattr(
        builder,
        "get_settings",
        lambda: fake_settings,
    )

    monkeypatch.setattr(
        builder,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: fake_model,
    )

    # Create five unique relevant postings per attempt.
    attempt_postings = []

    for attempt in range(1, 4):
        postings = create_mock_postings(5)

        for index, posting in enumerate(postings, start=1):
            posting["posting_id"] = (
                f"attempt-{attempt}-job-{index:03d}"
            )

        attempt_postings.append(postings)

    search_call_count = 0
    search_arguments = []

    @tool("search_jobs")
    def fake_search_jobs(
        query: str,
        location: str,
        results_per_page: int = 50,
        page: int = 1,
        target_postings: int = 100,
        date_range_days: int = 30,
    ) -> dict:
        """Return a different small result set for each attempt."""

        nonlocal search_call_count

        search_call_count += 1
        search_arguments.append(
            {
                "query": query,
                "location": location,
                "target_postings": target_postings,
                "date_range_days": date_range_days,
            }
        )

        current_postings = list(
            attempt_postings[search_call_count - 1]
        )

        # Deliberately return an old posting again to verify deduplication.
        if search_call_count > 1:
            current_postings.append(
                attempt_postings[0][0]
            )

        return {
            "query": query,
            "location": location,
            "target_postings": target_postings,
            "date_range_days": date_range_days,
            "total_available": len(current_postings),
            "returned_count": len(current_postings),
            "pages_fetched": 1,
            "excluded_old": 0,
            "excluded_undated": 0,
            "target_met": False,
            "postings": current_postings,
        }

    monkeypatch.setattr(
        builder,
        "search_jobs",
        fake_search_jobs,
    )

    graph = builder.build_graph(enable_retrieval=True)

    result = graph.invoke(
        {
            "request": {
                "role": "Python Backend Developer",
                "location": "Bengaluru",
                "seniority": "mid",
                "work_mode": "any",
                "currency": "INR",
                "salary_period": "yearly",
            }
        },
        config={
            "configurable": {
                "thread_id": "retry-workflow-integration-test",
            }
        },
    )

    # Three searches: initial attempt + two retries.
    assert search_call_count == 3
    assert fake_model.invoke_count == 6

    # Each attempt contributes five new postings.
    assert len(result["postings"]) == 15
    assert len(result["seen_posting_ids"]) == 15
    assert len(set(result["seen_posting_ids"])) == 15

    # The graph must exhaust both retries.
    assert result["search_attempt"] == 2
    assert result["retrieval_metadata"]["sufficient"] is False
    assert result["relevance_metrics"]["eligible_count"] == 15

    # Verify the retry instructions reached the model.
    first_retry_messages = fake_model.invocation_messages[2]
    second_retry_messages = fake_model.invocation_messages[4]

    assert any(
        "Python Backend Engineer" in str(message.content)
        for message in first_retry_messages
        if hasattr(message, "content")
    )

    assert any(
        '"date_range_days": 90' in str(message.content)
        for message in second_retry_messages
        if hasattr(message, "content")
    )

    # The graph must continue despite insufficient results.
    assert len(result["analysis_batches"]) == 1
    assert result["aggregated_results"]["analyzed_posting_count"] == 15
    assert result["final_brief"] is not None
    assert result["markdown_report"]
    assert result["execution_status"] == "report_completed"

    assert any(
        "Maximum search retries exhausted" in warning
        for warning in result["warnings"]
    )


def test_full_workflow_processes_201_postings_in_five_batches(
    monkeypatch,
    fake_settings,
):
    """Verify the production graph processes all 201 postings."""

    postings = create_mock_postings(201)
    fake_model = FakeGeminiModel()

    monkeypatch.setattr(
        builder,
        "get_settings",
        lambda: fake_settings,
    )

    monkeypatch.setattr(
        builder,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: fake_model,
    )

    @tool("search_jobs")
    def fake_search_jobs(
        query: str,
        location: str,
        results_per_page: int = 50,
        page: int = 1,
        target_postings: int = 100,
        date_range_days: int = 30,
    ) -> dict:
        """Return 201 deterministic mock job postings."""

        return {
            "query": query,
            "location": location,
            "target_postings": target_postings,
            "date_range_days": date_range_days,
            "total_available": len(postings),
            "returned_count": len(postings),
            "pages_fetched": 1,
            "excluded_old": 0,
            "excluded_undated": 0,
            "target_met": True,
            "postings": postings,
        }

    monkeypatch.setattr(
        builder,
        "search_jobs",
        fake_search_jobs,
    )

    graph = builder.build_graph(enable_retrieval=True)

    result = graph.invoke(
        {
            "request": {
                "role": "Python Backend Developer",
                "location": "Bengaluru",
                "seniority": "mid",
                "work_mode": "any",
                "currency": "INR",
                "salary_period": "yearly",
            }
        },
        config={
            "configurable": {
                "thread_id": "large-volume-integration-test",
            }
        },
    )

    # Verify retrieval.
    assert len(result["postings"]) == 201
    assert len(result["eligible_postings"]) == 201
    assert len(result["seen_posting_ids"]) == 201
    assert len(set(result["seen_posting_ids"])) == 201

    # Verify all postings were divided into five batches.
    assert len(result["analysis_batches"]) == 5
    assert [
        len(batch) for batch in result["analysis_batches"]
    ] == [50, 50, 50, 50, 1]

    # Verify every posting was included exactly once.
    flattened_postings = [
        posting
        for batch in result["analysis_batches"]
        for posting in batch
    ]

    assert flattened_postings == result["eligible_postings"]

    # Verify all five batches were analyzed.
    assert len(result["batch_results"]) == 5
    assert result["current_batch_index"] == 5

    assert (
        fake_model.structured_schemas.count(
            BatchQualitativeAnalysis
        ) == 5
    )

    # Verify aggregation and final report.
    assert (
        result["aggregated_results"]["analyzed_posting_count"]
        == 201
    )
    assert result["final_brief"] is not None
    assert result["markdown_report"]
    assert result["execution_status"] == "report_completed"
