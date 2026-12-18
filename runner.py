from typing import Any

from evaluations.metrics import evaluate_report
from evaluations.llm_judge import evaluate_with_llm_judge

def evaluate_workflow_state(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate a completed Talent Market Scout workflow state.
    """

    required_fields = [
        "final_brief",
        "eligible_postings",
        "aggregated_results",
        "batch_results",
    ]

    missing_fields = [
        field
        for field in required_fields
        if field not in state or state[field] is None
    ]

    if missing_fields:
        raise ValueError(
            f"Cannot evaluate incomplete workflow state. "
            f"Missing fields: {missing_fields}"
        )

    if state.get("execution_status") != "report_completed":
        raise ValueError(
            "Cannot evaluate workflow before report generation is complete."
        )

    return evaluate_report(
        final_brief=state["final_brief"],
        eligible_postings=state["eligible_postings"],
        aggregated_results=state["aggregated_results"],
        batch_results=state["batch_results"],
    )


def evaluate_workflow_with_judge(
    state: dict[str, Any],
) -> dict[str, Any]:
    """
    Run deterministic evaluation and qualitative LLM judging.
    """

    required_fields = [
        "request",
        "final_brief",
        "eligible_postings",
        "aggregated_results",
        "batch_results",
    ]

    missing_fields = [
        field
        for field in required_fields
        if field not in state or state[field] is None
    ]

    if missing_fields:
        raise ValueError(
            f"Cannot run combined evaluation. "
            f"Missing fields: {missing_fields}"
        )

    if state.get("execution_status") != "report_completed":
        raise ValueError(
            "Cannot evaluate workflow before report generation is complete."
        )

    deterministic = evaluate_workflow_state(state)

    judge_result = evaluate_with_llm_judge(
        request=state["request"],
        final_brief=state["final_brief"],
        eligible_postings=state["eligible_postings"],
        deterministic_evaluation=deterministic,
    )

    dimensions = [
        judge_result["role_location_relevance"]["score"],
        judge_result["evidence_grounding"]["score"],
        judge_result["hiring_outlook_consistency"]["score"],
    ]

    qualitative_passed = (
        all(score >= 3 for score in dimensions)
        and not judge_result["unsupported_claims"]
    )

    return {
        "deterministic": deterministic,
        "llm_judge": judge_result,
        "qualitative_passed": qualitative_passed,
        "overall_passed": (
            deterministic["passed"] and qualitative_passed
        ),
        "judge_sample_size": min(
            20,
            len(state["eligible_postings"]),
        ),
        "judge_scope": (
            "Qualitative assessment based on at most 20 sampled postings. "
            "Not a complete review of the entire dataset."
        ),
    }
