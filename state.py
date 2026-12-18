from typing import Any, TypedDict
from typing import Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ScoutState(TypedDict, total=False):

    # Original hiring request
    request: dict[str, Any]

    # Clarification workflow
    needs_clarification: bool
    clarification_questions: list[dict[str, Any]]
    clarification_answers: dict[str, str]

    # Search planning
    search_plan: dict[str, Any]
    search_plan_approved: bool

    # Job retrieval
    postings: list[dict[str, Any]]
    seen_posting_ids: list[str]
    search_attempt: int

    # Analysis
    analysis_batches: list[dict[str, Any]]
    batch_results: list[dict[str, Any]]
    current_batch_index: int
    aggregated_results: dict[str, Any]

    # Final output
    final_brief: dict[str, Any] | None
    markdown_report: str | None
    
    # Execution tracking
    execution_status: str
    questions_asked: list[str]
    assumptions: list[str]
    warnings: list[str]
    errors: list[str]

    # Gemini and tool execution tracking
    messages: Annotated[list[AnyMessage], add_messages]
    tool_call_count: int

    # Relevance evaluation
    evaluated_postings: list[dict[str, Any]]
    eligible_postings: list[dict[str, Any]]
    relevance_metrics: dict[str, Any]

    # Retrieval metadata
    retrieval_metadata: dict[str, Any]
    
    # Execution observability
    execution_id: str
