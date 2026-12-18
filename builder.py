from typing import Any
import re
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)
import json
import ast
from app.schemas.analysis import MarketRecommendations
from app.services.relevance import evaluate_postings
from app.services.batching import create_analysis_batches

from langchain_core.messages import HumanMessage, ToolMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt

from app.config import get_settings
from app.graph.state import ScoutState
from app.schemas import (
    ClarificationQuestion,
    HiringRequest,
    HiringRequestDraft,
    SearchPlan,
)
from app.tools.job_search import search_jobs
from app.services.search_planning import (
    broaden_search_plan,
    calculate_additional_target,
)
from app.schemas import (
    BatchAnalysis,
    BatchQualitativeAnalysis,
    MarketInsight,
    SalaryStatistics,
    SkillObservation,
    SalaryObservation,
    BriefNarrative,
    MarketBrief,
    RunNotes,
)

from app.services.salary_analysis import (
    analyze_salary,
    extract_salary_observations,
)
from app.services.aggregation import aggregate_batch_results
from app.services.report_generation import (
    build_salary_recommendation,
    calculate_salary_disclosure_rate,
    rank_skills,
    render_markdown_report,
)

def assess_request_node(state: ScoutState) -> dict[str, Any]:
    """
    Validate the request as a draft and identify missing
    or ambiguous information before strict validation.
    """

    draft = HiringRequestDraft.model_validate(
        state["request"]
    )

    request = draft.model_dump(exclude_none=True)

    questions = []

    if not draft.role:
        questions.append(
            ClarificationQuestion(
                question_id="role",
                question="Which job role should we research?",
                reason="A job role is required for relevant job-market research.",
            ).model_dump()
        )

    elif draft.role.lower() in {
        "engineer",
        "developer",
        "analyst",
        "manager",
    }:
        questions.append(
            ClarificationQuestion(
                question_id="role",
                question="Which engineering or professional discipline do you mean?",
                reason="The supplied role is too broad to identify relevant postings.",
            ).model_dump()
        )

    if not draft.location:
        questions.append(
            ClarificationQuestion(
                question_id="location",
                question="Which city or geographic market should we search?",
                reason="A location is required for market analysis.",
            ).model_dump()
        )

    return {
        "request": request,
        "needs_clarification": bool(questions),
        "clarification_questions": questions,
        "execution_status": (
            "clarification_required"
            if questions
            else "request_validated"
        ),
    }



def route_after_assessment(state: ScoutState) -> str:
    """
    Route the graph based on the clarification decision.
    """

    if state.get("needs_clarification", False):
        return "clarify"

    return "plan_search"


def clarify_request_node(state: ScoutState) -> dict[str, Any]:
    """
    Pause execution and wait for human answers.
    """

    answers = interrupt(
        {
            "type": "clarification_required",
            "message": "Please clarify your hiring request.",
            "questions": state.get("clarification_questions", []),
        }
    )

    if not isinstance(answers, dict):
        raise ValueError(
            "Clarification answers must be a dictionary."
        )

    request = dict(state["request"])

    for field in (
        "role",
        "location",
        "seniority",
        "work_mode",
        "currency",
        "salary_period",
    ):
        if field in answers and answers[field] is not None:
            request[field] = answers[field]

    validated_request = HiringRequest.model_validate(request)

    return {
        "request": validated_request.model_dump(),
        "clarification_answers": answers,
        "needs_clarification": False,
        "execution_status": "clarification_completed",
        "questions_asked": [
            question["question"]
            for question in state.get(
                "clarification_questions", []
            )
        ],
    }


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """
    Construct an initial deterministic search plan.
    """

    settings = get_settings()

    request = HiringRequest.model_validate(state["request"])

    plan = SearchPlan(
        search_titles=[request.role],
        location=request.location,
        target_postings=settings.DEFAULT_TARGET_POSTINGS,
        seniority=request.seniority,
        work_mode=request.work_mode,
    )

    return {
        "search_plan": plan.model_dump(mode="json"),
        "search_attempt": 0,
        "execution_status": "search_plan_ready",
    }

MAX_TOOL_CALLS = 4

def is_retryable_gemini_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)

    return status_code in {
        429, 500, 502, 503, 504
    }


@retry(
    retry=retry_if_exception(is_retryable_gemini_error),
    wait=wait_exponential(
        multiplier=1,
        min=2,
        max=8,
    ),
    stop=stop_after_attempt(3),
    reraise=True,
)
def invoke_gemini(model, messages):
    return model.invoke(messages)

def is_retryable_gemini_error(
    exc: Exception,
) -> bool:
    """
    Retry only temporary Gemini API failures.
    """

    status_code = getattr(exc, "status_code", None)

    if status_code is None:
        status_code = getattr(exc, "code", None)

    if status_code in {429, 500, 502, 503, 504}:
        return True

    error_message = str(exc)

    match = re.search(
        r"\b(429|500|502|503|504)\b",
        error_message,
    )

    return match is not None


@retry(
    retry=retry_if_exception(
        is_retryable_gemini_error
    ),
    wait=wait_exponential(
        multiplier=1,
        min=2,
        max=8,
    ),
    stop=stop_after_attempt(3),
    reraise=True,
)
def invoke_gemini(model, prompt):
    """
    Execute a Gemini request with bounded retries.
    """

    return model.invoke(prompt)

def call_model_node(state: ScoutState, model_with_tools):
    messages = state.get("messages", [])
    new_messages = []

    if not messages:
        search_plan = state["search_plan"]

        prompt = f"""
        You are a job-market research agent.

        Your task is to retrieve real job postings using the
        available search_jobs tool.

        Search plan:
        {json.dumps(search_plan, indent=2)}

        Instructions:
        1. Use the search_jobs tool to retrieve actual postings.
        2. Search using the specified job titles and location.
        3. Do not invent job postings or API results.
        4. Do not claim that a search succeeded unless the
           tool returned results.
        5. Use the requested target_postings as your retrieval
           target. Do not exceed the tool's allowed page size.
        """

        human_message = HumanMessage(content=prompt)

        messages = [human_message]
        new_messages.append(human_message)

    response = invoke_gemini(model_with_tools, messages)

    requested_calls = len(response.tool_calls)

    new_messages.append(response)

    return {
    "messages": new_messages,
    "tool_call_count": (
        state.get("tool_call_count", 0) + requested_calls
    ),
    "execution_status": (
        "retrieval_completed"
        if not response.tool_calls
        else "retrieval_in_progress"
    ),
}


def route_after_model(state: ScoutState) -> str:
    """
    Route tool calls while enforcing a maximum call count.
    """

    route = tools_condition(state)

    if route == "tools":
        if state.get("tool_call_count", 0) > MAX_TOOL_CALLS:
            return "limit_reached"

        return "tools"

    return "evaluate"


def tool_limit_node(state: ScoutState) -> dict[str, Any]:
    """
    Stop execution when the tool-call limit is exceeded.
    """

    errors = list(state.get("errors", []))
    errors.append(
        f"Maximum tool-call limit of {MAX_TOOL_CALLS} exceeded."
    )

    return {
        "errors": errors,
        "execution_status": "tool_call_limit_reached",
    }


def route_after_batch_preparation(state: ScoutState) -> str:
    """Route empty batches to aggregation; otherwise start analysis."""

    batches = state.get("analysis_batches", [])

    if not batches:
        return "aggregate"

    return "analyze"


def route_after_batch_analysis(state: ScoutState) -> str:
    """Continue until every batch has been analyzed."""

    current_index = state.get("current_batch_index", 0)
    total_batches = len(state.get("analysis_batches", []))

    if current_index < total_batches:
        return "analyze"

    return "aggregate"


def build_graph(checkpointer=None, enable_retrieval=False):
    graph = StateGraph(ScoutState)

    # --------------------------------------------------
    # Core workflow nodes
    # --------------------------------------------------

    graph.add_node(
        "assess_request",
        assess_request_node,
    )

    graph.add_node(
        "clarify_request",
        clarify_request_node,
    )

    graph.add_node(
        "plan_search",
        plan_search_node,
    )

    graph.add_edge(START, "assess_request")

    graph.add_conditional_edges(
        "assess_request",
        route_after_assessment,
        {
            "clarify": "clarify_request",
            "plan_search": "plan_search",
        },
    )

    graph.add_edge(
        "clarify_request",
        "plan_search",
    )

    # --------------------------------------------------
    # Retrieval and analysis workflow
    # --------------------------------------------------

    if enable_retrieval:
        settings = get_settings()

        model = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0,
            max_retries=0,
        )

        model_with_tools = model.bind_tools([search_jobs])

        # Register all retrieval and analysis nodes.

        graph.add_node(
            "call_model",
            lambda state: call_model_node(
                state,
                model_with_tools,
            ),
        )

        graph.add_node(
            "tools",
            ToolNode([search_jobs]),
        )

        graph.add_node(
            "collect_postings",
            collect_postings_node,
        )

        graph.add_node(
            "tool_limit",
            tool_limit_node,
        )

        graph.add_node(
            "evaluate_relevance",
            evaluate_relevance_node,
        )

        graph.add_node(
            "broaden_search",
            broaden_search_node,
        )

        graph.add_node(
            "prepare_analysis_batches",
            prepare_analysis_batches_node,
        )

        graph.add_node(
            "analyze_batch",
            lambda state: analyze_batch_node(state, model),
        )

        # This node was missing in your previous implementation.
        graph.add_node(
            "aggregate_results",
            aggregate_results_node,
        )

        graph.add_node(
            "generate_report",
            lambda state: generate_report_node(state, model),
        )

        # --------------------------------------------------
        # Job retrieval and tool-calling edges
        # --------------------------------------------------

        graph.add_edge(
            "plan_search",
            "call_model",
        )

        graph.add_conditional_edges(
            "call_model",
            route_after_model,
            {
                "tools": "tools",
                "evaluate": "evaluate_relevance",
                "limit_reached": "tool_limit",
            },
        )

        graph.add_edge(
            "tools",
            "collect_postings",
        )

        graph.add_edge(
            "collect_postings",
            "call_model",
        )

        graph.add_edge(
            "tool_limit",
            "evaluate_relevance",
        )

        # --------------------------------------------------
        # Relevance evaluation and search retry
        # --------------------------------------------------

        graph.add_conditional_edges(
            "evaluate_relevance",
            route_after_relevance,
            {
                "retry": "broaden_search",
                "continue": "prepare_analysis_batches",
            },
        )

        graph.add_edge(
            "broaden_search",
            "call_model",
        )

        # --------------------------------------------------
        # Batch preparation and analysis loop
        # --------------------------------------------------

        graph.add_conditional_edges(
            "prepare_analysis_batches",
            route_after_batch_preparation,
            {
                "analyze": "analyze_batch",
                "aggregate": "aggregate_results",
            },
        )

        graph.add_conditional_edges(
            "analyze_batch",
            route_after_batch_analysis,
            {
                "analyze": "analyze_batch",
                "aggregate": "aggregate_results",
            },
        )

        # --------------------------------------------------
        # Aggregation and final report generation
        # --------------------------------------------------

        graph.add_edge(
            "aggregate_results",
            "generate_report",
        )

        graph.add_edge(
            "generate_report",
            END,
        )

    else:
        # Intake-only workflow without external retrieval.
        graph.add_edge(
            "plan_search",
            END,
        )

    # --------------------------------------------------
    # Checkpointing
    # --------------------------------------------------

    if checkpointer is None:
        checkpointer = MemorySaver()

    return graph.compile(
        checkpointer=checkpointer,
    )



def collect_postings_node(state: ScoutState) -> dict[str, Any]:
    """
    Extract complete postings from search tool responses,
    persist them in graph state, and compact tool messages.
    """
    postings = list(state.get("postings", []))
    seen_ids = set(state.get("seen_posting_ids", []))
    warnings = list(state.get("warnings", []))
    compacted_messages = []

    summary_fields = (
        "query",
        "location",
        "target_postings",
        "date_range_days",
        "total_available",
        "returned_count",
        "pages_fetched",
        "excluded_old",
        "excluded_undated",
        "target_met",
    )

    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage):
            continue


        if message.name != "search_jobs":
            continue

        try:
            if isinstance(message.content, dict):
                result = message.content
            elif isinstance(message.content, str):
                try:
                    result = json.loads(message.content)
                except json.JSONDecodeError:
                    result = ast.literal_eval(message.content)
            else:
                warnings.append(
                    "search_jobs returned an unsupported content format."
                )
                continue

            if not isinstance(result, dict):
                warnings.append(
                    "search_jobs returned an unexpected result format."
                )
                continue

            returned_postings = result.get("postings")

            # Already-compacted messages do not contain postings.
            if returned_postings is None:
                continue

            if not isinstance(returned_postings, list):
                warnings.append(
                    "search_jobs result did not contain a valid postings list."
                )
                continue

            for posting in returned_postings:
                if not isinstance(posting, dict):
                    continue

                posting_id = str(posting.get("posting_id", "")).strip()

                if not posting_id:
                    warnings.append(
                        "Skipped a posting without a valid posting_id."
                    )
                    continue

                if posting_id not in seen_ids:
                    postings.append(posting)
                    seen_ids.add(posting_id)

            # Keep search metadata, but remove full descriptions and postings
            # from the conversation history sent back to the LLM.
            summary = {
                key: result[key]
                for key in summary_fields
                if key in result
            }
            summary["status"] = "search_completed"
            summary["returned_count"] = len(returned_postings)

            compacted_messages.append(
                message.model_copy(
                    update={"content": json.dumps(summary)}
                )
            )

        except (TypeError, ValueError, SyntaxError) as exc:
            warnings.append(
                f"Could not parse search_jobs response: "
                f"content_type={type(message.content).__name__}, "
                f"error={exc!r}, "
                f"preview={str(message.content)[:300]!r}"
            )
    return {
        "postings": postings,
        "seen_posting_ids": list(seen_ids),
        "warnings": warnings,
        "messages": compacted_messages,
    }


def evaluate_relevance_node(state: ScoutState) -> dict[str, Any]:
    """
    Evaluate retrieved postings against the requested role and location.
    """

    settings = get_settings()
    request = HiringRequest.model_validate(state["request"])

    result = evaluate_postings(
        postings=state.get("postings", []),
        role=request.role,
        location=request.location,
    )

    metrics = result["relevance_metrics"]

    sufficient = (
        metrics["eligible_count"]
        >= settings.MIN_RELEVANT_POSTINGS
    )

    warnings = list(state.get("warnings", []))

    insufficient_warning = (
        "The retrieved postings do not meet the minimum "
        f"relevance threshold of {settings.MIN_RELEVANT_POSTINGS}."
    )

    if (
        not sufficient
        and state.get("search_attempt", 0)
        >= settings.MAX_SEARCH_RETRIES
    ):
        warnings.append(
            "Maximum search retries exhausted. "
            "Continuing with the available relevant postings."
        )

    if not sufficient and insufficient_warning not in warnings:
        warnings.append(insufficient_warning)

    return {
        "evaluated_postings": result["evaluated_postings"],
        "eligible_postings": result["eligible_postings"],
        "relevance_metrics": metrics,
        "retrieval_metadata": {
            "minimum_required": settings.MIN_RELEVANT_POSTINGS,
            "sufficient": sufficient,
            "search_attempt": state.get("search_attempt", 0),
        },
        "warnings": warnings,
        "execution_status": (
            "retrieval_sufficient"
            if sufficient
            else "retrieval_insufficient"
        ),
    }


def prepare_analysis_batches_node(
    state: ScoutState,
) -> dict[str, Any]:
    """
    Split eligible job postings into batches for analysis.
    """

    settings = get_settings()

    eligible_postings = state.get("eligible_postings", [])

    batches = create_analysis_batches(
        postings=eligible_postings,
        batch_size=settings.ANALYSIS_BATCH_SIZE,
    )

    return {
        "analysis_batches": batches,
        "batch_results": [],
        "current_batch_index": 0,
        "execution_status": "analysis_batches_ready",
    }


def analyze_batch_node(
    state: ScoutState,
    model,
) -> dict[str, Any]:
    """
    Analyze one batch using Gemini for qualitative insights
    and Python for deterministic numerical calculations.
    """

    batches = state.get("analysis_batches", [])
    batch_index = state.get("current_batch_index", 0)

    if not 0 <= batch_index < len(batches):
       raise ValueError("Current batch index is out of range.")
    batch = batches[batch_index]

    request = HiringRequest.model_validate(state["request"])

    # Keep the LLM input focused on relevant job information.
    job_data = [
        {
            "posting_id": posting["posting_id"],
            "title": posting.get("title", ""),
            "company": posting.get("company", ""),
            "location": posting.get("location", ""),
            "description": posting.get("description", "")[:2000],
        }
        for posting in batch
    ]

    valid_posting_ids = {
        str(posting["posting_id"])
        for posting in batch
    }

    structured_model = model.with_structured_output(
        BatchQualitativeAnalysis
    )

    prompt = f"""
    You are an experienced labor-market research analyst.

    Analyze the following batch of job postings.

    Job postings:
    {json.dumps(job_data, indent=2, default=str)}

    Requirements:

    1. Identify meaningful demand observations.
    2. Identify technical and professional skills requested.
    3. Associate every observation with supporting posting IDs.
    4. A posting ID may only be used if it appears in the supplied data.
    5. Do not invent companies, postings, salaries, or evidence.
    6. Do not calculate salary statistics.
    7. Do not claim a skill is common based on unsupported evidence.
    8. Return concise, evidence-based observations.
    """

    qualitative = invoke_gemini(
    structured_model,
    prompt,
)

   
    # Validate and sanitize demand observations.
    demand_observations = []
    all_evidence_ids = set()
    limitations = list(qualitative.limitations)

    for observation in qualitative.demand_observations:
        evidence_ids = sorted(
            {
                posting_id
                for posting_id in observation.evidence_posting_ids
                if posting_id in valid_posting_ids
            }
        )

        if not evidence_ids:
            limitations.append(
                "Discarded a demand observation without valid evidence."
            )
            continue

        demand_observations.append(
            MarketInsight(
                claim=observation.claim,
                confidence=observation.confidence,
                posting_count=len(evidence_ids),
                sample_size=len(batch),
                evidence_posting_ids=evidence_ids,
                explanation=observation.explanation,
            )
        )

        all_evidence_ids.update(evidence_ids)

   
    # Validate and sanitize skill observations.
    
    # Validate and sanitize skill observations.
    skill_names = set()
    validated_skill_observations = []

    for skill in qualitative.skills:
        evidence_ids = sorted({
            posting_id
            for posting_id in skill.evidence_posting_ids
            if posting_id in valid_posting_ids
        })

        skill_name = skill.skill.strip()

        if not evidence_ids or not skill_name:
            limitations.append(
                f"Discarded skill '{skill.skill}' without valid evidence."
            )
            continue

        validated_skill_observations.append(
            SkillObservation(
                skill=skill_name,
                evidence_posting_ids=evidence_ids,
            )
        )

        skill_names.add(skill_name)
        all_evidence_ids.update(evidence_ids)

    # Calculate salary statistics deterministically.
    salary_data = analyze_salary(
        postings=batch,
        currency=request.currency,
        period=request.salary_period,
    )

    salary_observations = [
        SalaryObservation.model_validate(observation)
        for observation in extract_salary_observations(
            postings=batch,
            currency=request.currency,
            period=request.salary_period,
        )
    ]

    salary_statistics = SalaryStatistics(
        median=salary_data["median"],
        lower_quartile=salary_data["lower_quartile"],
        upper_quartile=salary_data["upper_quartile"],
        currency=salary_data["currency"],
        period=salary_data["period"],
        disclosed_salary_count=salary_data["disclosed_salary_count"],
    )

    if salary_data["excluded_period_count"]:
        limitations.append(
            f"{salary_data['excluded_period_count']} postings had "
            "salary periods that did not match the requested period."
        )

    if salary_data["excluded_currency_count"]:
        limitations.append(
            f"{salary_data['excluded_currency_count']} postings "
            "had a different or missing salary currency."
        )

    if salary_data["excluded_missing_count"]:
        limitations.append(
            f"{salary_data['excluded_missing_count']} postings "
            "had no usable disclosed salary."
        )

    result = BatchAnalysis(
        batch_number=batch_index + 1,
        analyzed_posting_count=len(batch),
        demand_observations=demand_observations,
        salary_statistics=salary_statistics,
        skills=sorted(skill_names),
        evidence_posting_ids=sorted(all_evidence_ids),
        limitations=limitations,
        skill_observations=validated_skill_observations,
        salary_observations=salary_observations,
    )

    batch_results = list(state.get("batch_results", []))
    batch_results.append(result.model_dump(mode="json"))

    return {
        "batch_results": batch_results,
        "current_batch_index": batch_index + 1,
        "execution_status": "batch_analysis_completed",
    }


def route_after_relevance(state: ScoutState) -> str:
    """
    Decide whether retrieval is sufficient or another
    search attempt is required.
    """

    settings = get_settings()

    sufficient = state.get(
        "retrieval_metadata", {}
    ).get("sufficient", False)

    search_attempt = state.get("search_attempt", 0)

    if sufficient:
        return "continue"

    if search_attempt < settings.MAX_SEARCH_RETRIES:
        return "retry"

    return "continue"


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """
    Expand the search plan and calculate the additional
    number of raw postings required for the next attempt.
    """

    settings = get_settings()

    next_attempt = state.get("search_attempt", 0) + 1

    if next_attempt > settings.MAX_SEARCH_RETRIES:
        raise ValueError("Maximum search retries exceeded.")

    metrics = state.get("relevance_metrics", {})

    retrieved_count = metrics.get("retrieved_count", 0)
    relevant_count = metrics.get("eligible_count", 0)

    additional_target = calculate_additional_target(
        retrieved_count=retrieved_count,
        relevant_count=relevant_count,
        minimum_required=settings.MIN_RELEVANT_POSTINGS,
        max_additional=settings.DEFAULT_TARGET_POSTINGS,
    )

    updated_plan = broaden_search_plan(
        search_plan=state["search_plan"],
        search_attempt=next_attempt,
    )

    updated_plan["target_postings"] = additional_target

    prompt = f"""
    The previous search attempt did not retrieve enough
    relevant job postings.

    Execute search attempt {next_attempt} of
    {settings.MAX_SEARCH_RETRIES}.

    Updated search plan:
    {json.dumps(updated_plan, indent=2)}

    Retrieval target:
    Use {additional_target} as the target_postings value
    for each search_jobs tool call during this retry.

    Important:
    This is a per-call target, not an aggregate retry budget.
    Instructions:
    1. Use the search_jobs tool to retrieve real postings.
    2. Use the updated search titles.
    3. Keep the requested location unchanged.
    4. Use the updated date range.
    5. Avoid repeating searches unnecessarily.
    6. Do not invent job postings or API results.
    """

    return {
        "search_plan": updated_plan,
        "search_attempt": next_attempt,
        "tool_call_count": 0,
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            HumanMessage(content=prompt),
        ],
        "retrieval_metadata": {
            **state.get("retrieval_metadata", {}),
            "additional_target": additional_target,
            "search_attempt": next_attempt,
        },
        "execution_status": "search_retry_started",
    }

def aggregate_results_node(state: ScoutState) -> dict[str, Any]:
    """Combine analysis results from all batches."""

    request = HiringRequest.model_validate(state["request"])

    total_sample_size = len(state.get("eligible_postings", []))

    aggregated_results = aggregate_batch_results(
        batch_results=state.get("batch_results", []),
        total_sample_size=total_sample_size,
        currency=request.currency,
        period=request.salary_period,
    )

    return {
        "aggregated_results": aggregated_results,
        "execution_status": "aggregation_completed",
    }



def generate_report_node(
    state: ScoutState,
    model,
) -> dict[str, Any]:
    """Generate the final structured market brief and Markdown report."""

    request = HiringRequest.model_validate(state["request"])

    aggregated_results = state.get("aggregated_results")

    if not aggregated_results:
        raise ValueError(
            "Aggregated results are required before report generation."
        )

    analyzed_posting_count = aggregated_results[
        "analyzed_posting_count"
    ]

    salary_statistics = aggregated_results["salary_statistics"]
    skill_observations = aggregated_results["skill_observations"]
    demand_observations = aggregated_results["demand_observations"]

    existing_limitations = list(
        aggregated_results.get("limitations", [])
    )

    # Prepare evidence for qualitative narrative generation.
    evidence = {
        "role": request.role,
        "location": request.location,
        "analyzed_posting_count": analyzed_posting_count,
        "demand_observations": [
            observation.model_dump(mode="json")
            for observation in demand_observations
        ],
        "salary_statistics": salary_statistics.model_dump(mode="json"),
        "top_skills": [
            {
                "skill": observation.skill,
                "posting_count": len(
                    set(observation.evidence_posting_ids)
                ),
            }
            for observation in skill_observations
        ],
        "limitations": existing_limitations,
    }

    prompt = f"""
    You are preparing a professional hiring market research brief.

    Generate a concise narrative using only the supplied evidence.

    Market evidence:
    {json.dumps(evidence, indent=2)}

    STRICT EVIDENCE RULES:

    1. Describe only patterns observed in the supplied job postings.
    2. Do not claim that the market is shifting, growing, declining,
       increasing, decreasing, or changing over time.
       Historical or time-series evidence has not been supplied.
    3. Do not generalize the sample findings to the entire
       Bengaluru job market.
    4. Do not describe a skill as dominant, widespread, or highly
       demanded unless its posting count supports that description.
    5. Do not invent employer demand, market statistics,
       salary figures, or skill frequencies.
    6. Treat the analyzed posting count as the size of this dataset,
       not as the total number of jobs in the market.
    7. Carefully consider the supplied limitations. If the dataset
       is concentrated among a small number of recruiters or
       employers, explicitly acknowledge the potential sampling bias.
    8. Do not make claims about recruiter concentration unless
       that limitation is present in the supplied evidence.
    9. Do not interpret missing salary data as low salaries.
    10. Base the hiring outlook only on the observed role requirements,
        skill combinations, and other supplied evidence.
    11. If the sample is zero or insufficient, explicitly state
        that a reliable market assessment cannot be made.
    12. Do not present assumptions or interpretations as facts.

    OUTPUT REQUIREMENTS:

    1. Write the market summary in exactly 2-3 sentences.
    2. Select exactly one hiring outlook:
       - Favourable
       - Competitive
       - Hard to fill
    3. Explain the selected outlook using specific supplied evidence.
    4. Keep the explanation consistent with the sample limitations.
    5. Return only the requested structured narrative.
    """

    narrative_model = model.with_structured_output(BriefNarrative)

    narrative = invoke_gemini(
    narrative_model,
    prompt,
)

    # Deterministic calculations and recommendations.
    salary_recommendation = build_salary_recommendation(
        salary_statistics
    )

    top_skills = rank_skills(skill_observations)

    salary_disclosure_rate = calculate_salary_disclosure_rate(
        disclosed_salary_count=salary_statistics.disclosed_salary_count,
        analyzed_posting_count=analyzed_posting_count,
    )

    recommendations = MarketRecommendations(
        suggested_job_title=request.role,
        salary_band=salary_recommendation,
        top_skills=top_skills,
    )

    # Collect research notes and limitations.
    warnings = list(state.get("warnings", []))
    errors = list(state.get("errors", []))

    limitations = list(existing_limitations)
    limitations.extend(warnings)
    limitations.extend(errors)

    limitations = sorted(set(limitations))

    run_notes = RunNotes(
        questions_asked=state.get("questions_asked", []),
        answers_given=state.get("clarification_answers", {}),
        postings_analyzed=analyzed_posting_count,
        assumptions=state.get("assumptions", []),
        limitations=limitations,
        search_attempts=state.get("search_attempt", 0) + 1,
    )

    market_brief = MarketBrief(
        summary=narrative.summary,
        salary_disclosure_rate=salary_disclosure_rate,
        insights=demand_observations,
        recommendations=recommendations,
        hiring_outlook=narrative.hiring_outlook,
        hiring_outlook_reason=narrative.hiring_outlook_reason,
        run_notes=run_notes,
    )

    markdown_report = render_markdown_report(market_brief)

    return {
        "final_brief": market_brief.model_dump(mode="json"),
        "markdown_report": markdown_report,
        "execution_status": "report_completed",
    }
