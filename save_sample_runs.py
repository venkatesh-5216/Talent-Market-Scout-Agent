
import json
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.graph.builder import build_graph


ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "samples"


def make_initial_state(role: str) -> dict[str, Any]:
    return {
        "request": {
            "role": role,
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


def save_sample(
    sample_id: str,
    result: dict[str, Any],
    clarification: dict[str, Any] | None = None,
) -> None:
    if result.get("execution_status") != "report_completed":
        raise RuntimeError(
            f"{sample_id} did not complete: "
            f"{result.get('execution_status')}; "
            f"errors={result.get('errors', [])}"
        )

    brief = result.get("final_brief")
    report = result.get("markdown_report")

    if brief is None or not isinstance(report, str) or not report.strip():
        raise RuntimeError(f"{sample_id} is missing its final brief or Markdown report.")

    if hasattr(brief, "model_dump"):
        brief = brief.model_dump(mode="json")

    data = {
        "sample_id": sample_id,
        "request": result.get("request"),
        "execution_status": result.get("execution_status"),
        "tool_call_count": result.get("tool_call_count", 0),
        "retrieved_posting_count": len(result.get("postings", [])),
        "relevance_metrics": result.get("relevance_metrics", {}),
        "retrieval_metadata": result.get("retrieval_metadata", {}),
        "final_brief": brief,
        "clarification_interaction": clarification,
        "warnings": result.get("warnings", []),
        "errors": result.get("errors", []),
    }

    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    json_path = SAMPLES_DIR / f"{sample_id}.json"
    markdown_path = SAMPLES_DIR / f"{sample_id}.md"

    json_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    markdown_content = f"# {sample_id.replace('_', ' ').title()}\n\n"

    if clarification:
        markdown_content += (
            "## Clarification interaction\n\n"
            f"**Initial request:** {clarification['initial_role']}\n\n"
            f"**Clarification prompt:** {clarification['prompt']}\n\n"
            f"**User response:** {clarification['answer']}\n\n"
            "---\n\n"
        )

    markdown_content += report.strip() + "\n"
    markdown_path.write_text(markdown_content, encoding="utf-8")

    print(f"Saved: {json_path.relative_to(ROOT)}")
    print(f"Saved: {markdown_path.relative_to(ROOT)}")


def main() -> None:
    graph = build_graph(enable_retrieval=True)

    # Sample 1: A sufficiently clear request.
    print("\nRunning sample 1: clear request...")

    clear_config = {
        "configurable": {"thread_id": "sample-clear-request"}
    }

    clear_result = graph.invoke(
        make_initial_state("Python Developer"),
        config=clear_config,
    )

    save_sample("sample_01_clear_request", clear_result)

    # Sample 2: An ambiguous role requiring clarification.
    print("\nRunning sample 2: ambiguous request...")

    ambiguous_config = {
        "configurable": {"thread_id": "sample-clarified-request"}
    }

    initial_role = "Engineer"

    paused_result = graph.invoke(
        make_initial_state(initial_role),
        config=ambiguous_config,
    )

    interrupts = paused_result.get("__interrupt__", [])

    if not interrupts:
        raise RuntimeError(
            "Expected the ambiguous request to pause for clarification, "
            "but no interrupt was returned."
        )

    clarification_prompt = str(interrupts[0].value)

    print("Graph paused for clarification.")
    print("Clarification prompt:", clarification_prompt)

    answer = "Python Backend Developer"

    print("Resuming with answer:", answer)

    clarified_result = graph.invoke(
        Command(resume={"role": answer}),
        config=ambiguous_config,
    )

    save_sample(
        "sample_02_clarified_request",
        clarified_result,
        clarification={
            "initial_role": initial_role,
            "prompt": clarification_prompt,
            "answer": answer,
        },
    )

    print("\nBoth sample runs completed and saved.")


if __name__ == "__main__":
    main()
