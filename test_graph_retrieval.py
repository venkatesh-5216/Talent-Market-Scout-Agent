
from langgraph.types import Command

from app.graph.builder import build_graph
from app.services.relevance import evaluate_postings
from evaluations.runner import evaluate_workflow_with_judge

def inspect_message_history(messages):
    print("\n--- MESSAGE HISTORY DIAGNOSTIC ---")

    for index, message in enumerate(messages):
        print(f"\nMessage {index + 1}")
        print("Class:", type(message).__name__)
        print("Type:", message.type)
        print("Content:", str(message.content)[:200])

        if hasattr(message, "tool_calls"):
            print("Tool calls:", message.tool_calls)

        if hasattr(message, "tool_call_id"):
            print("Tool call ID:", message.tool_call_id)

        if hasattr(message, "name"):
            print("Name:", message.name)

def print_relevance_diagnostics(postings):
    print("\n--- POSTING SAMPLE ---")

    for posting in postings[:15]:
        print(
            {
                "posting_id": posting.get("posting_id"),
                "title": posting.get("title"),
                "location": posting.get("location"),
            }
        )

    relevance = evaluate_postings(
        postings=postings,
        role="Python Developer",
        location="Bengaluru, India",
    )

    print("\n--- RELEVANCE BREAKDOWN ---")
    print(relevance["relevance_metrics"])

    print("\n--- FIRST 15 RELEVANCE RESULTS ---")

    for item in relevance["evaluated_postings"][:15]:
        print(item)

def main() -> None:
    graph = build_graph(enable_retrieval=True)

    initial_state = {
        "request": {
            "role": "Python Developer",
            "location": "Bengaluru, India",
            "seniority": "any",
            "work_mode": "any",
            "currency": "INR",
            "salary_period": "yearly",
        },
        "messages": [],
        "tool_call_count": 0,
        "postings": [],
        "errors": [],
        "warnings": [],
    }

    config = {
        "configurable": {
            "thread_id": "retrieval-test-001"
        }
    }

    print("Starting LangGraph retrieval test...\n")

    try:
        result = graph.invoke(initial_state, config=config)

    except Exception as exc:
        print("\nGraph execution failed:", repr(exc))

        snapshot = graph.get_state(config)
        messages = snapshot.values.get("messages", [])

        inspect_message_history(messages)

        print("\nLast checkpointed node:", snapshot.next)

        raise

    print("\nGraph execution completed.")
    print("Execution status:", result.get("execution_status"))
    print("Tool calls:", result.get("tool_call_count", 0))
    print("Errors:", result.get("errors", []))

    print("\nWarnings:")
    for warning in result.get("warnings", []):
        print(warning)

    print("\nConversation history:")

    for message in result.get("messages", []):
        print("\nMessage type:", message.type)

        if message.type == "ai":
            print("Tool calls:", message.tool_calls)

        print("Content:", message.content)

    postings = result.get("postings", [])

    print("\nRetrieved postings stored in state:")
    print("Count:", len(postings))

    print_relevance_diagnostics(postings)

    print(
        "\nTool message diagnostics:",
        result.get("tool_message_diagnostics", []),
    )

    if result.get("execution_status") == "report_completed":
        print("\n--- EVALUATION RESULTS ---")

        evaluation = evaluate_workflow_with_judge(result)

        deterministic = evaluation["deterministic"]
        judge = evaluation["llm_judge"]

        print("\nDeterministic Evaluation")
        print("Score:", f"{deterministic['score']:.2f}%")
        print("Passed checks:", deterministic["passed_checks"])
        print("Failed checks:", deterministic["failed_checks"])
        print(
            "Result:",
            "PASSED" if deterministic["passed"] else "FAILED",
        )

        if deterministic["failed_checks"] > 0:
            print("\nFailed deterministic checks:")

            for check in deterministic["checks"]:
                if not check["passed"]:
                    print(
                        f"- {check['name']}: "
                        f"{check.get('details', check.get('message', 'No details available'))}"
                    )

        print("\nLLM Judge Evaluation")
        print("Sampled postings:", evaluation["judge_sample_size"])
        print("Sample scope:", evaluation["judge_scope"])

        for dimension in [
            "role_location_relevance",
            "evidence_grounding",
            "hiring_outlook_consistency",
        ]:
            result_dimension = judge[dimension]

            print(
                f"{dimension}: "
                f"{result_dimension['score']}/5"
            )
            print("  ", result_dimension["rationale"])

        print(
            "Unsupported claims:",
            judge["unsupported_claims"],
        )
        print("Strengths:", judge["strengths"])
        print("Concerns:", judge["concerns"])
        print("Assessment:", judge["overall_assessment"])

        print(
            "\nCombined result:",
            "PASSED" if evaluation["overall_passed"] else "FAILED",
        )

    else:
        print(
            "\nEvaluation skipped: "
            "the workflow did not complete report generation."
        )

if __name__ == "__main__":
    main()