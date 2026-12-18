
import json
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from evaluations.schemas import LLMJudgeResult


def _build_posting_sample(
    eligible_postings: list[dict[str, Any]],
    final_brief: dict[str, Any],
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Prioritize postings cited by report insights."""

    cited_ids = {
        str(posting_id)
        for insight in final_brief.get("insights", [])
        for posting_id in insight.get("evidence_posting_ids", [])
    }

    cited = []
    remaining = []

    for posting in eligible_postings:
        posting_id = str(posting.get("posting_id", ""))

        if posting_id in cited_ids:
            cited.append(posting)
        else:
            remaining.append(posting)

    selected = (cited + remaining)[:limit]

    return [
        {
            "posting_id": posting.get("posting_id"),
            "title": posting.get("title"),
            "company": posting.get("company"),
            "location": posting.get("location"),
            "description": str(
                posting.get("description", "")
            )[:1000],
        }
        for posting in selected
    ]


def evaluate_with_llm_judge(
    request: dict[str, Any],
    final_brief: dict[str, Any],
    eligible_postings: list[dict[str, Any]],
    deterministic_evaluation: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate qualitative report quality using Gemini.

    Deterministic checks remain authoritative for numerical
    correctness and evidence ID validation.
    """

    settings = get_settings()

    if not settings.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is required for LLM evaluation."
        )

    model = ChatGoogleGenerativeAI(
        model=(
            settings.EVAL_JUDGE_MODEL
            or settings.GEMINI_MODEL
        ),
        google_api_key=settings.GEMINI_API_KEY,
        temperature=0,
    )

    structured_model = model.with_structured_output(
        LLMJudgeResult
    )

    posting_sample = _build_posting_sample(
        eligible_postings=eligible_postings,
        final_brief=final_brief,
    )

    evidence = {
        "hiring_request": request,
        "final_report": final_brief,
        "posting_sample": posting_sample,
        "deterministic_evaluation": {
            "score": deterministic_evaluation.get("score"),
            "passed": deterministic_evaluation.get("passed"),
            "failed_checks": [
                check
                for check in deterministic_evaluation.get("checks", [])
                if not check.get("passed")
            ],
        },
    }

    prompt = f"""
You are an independent evaluator reviewing a Talent Market Scout
market research report.

Evaluate qualitative quality only.

The deterministic evaluator is responsible for numerical correctness,
salary calculations, posting counts, and evidence ID validation.
Do not override or repeat those checks.

Evaluation dimensions:

1. role_location_relevance:
   Does the report address the requested role, location, seniority,
   and work mode?

2. evidence_grounding:
   Are the qualitative insights and explanations supported by the
   supplied job posting sample? Consider whether cited evidence
   actually supports the claims.

3. hiring_outlook_consistency:
   Is the hiring outlook and its reasoning appropriately cautious
   and consistent with the available evidence and sample limitations?

Scoring:
- 1: Very poor or unsupported.
- 2: Significant problems.
- 3: Mixed or partially supported.
- 4: Good, with minor weaknesses.
- 5: Strongly supported and relevant.

For unsupported_claims, list specific claims that are not supported
by the supplied evidence. Do not treat missing evidence in this
limited sample as proof that a claim is false. State uncertainty
where appropriate.

Do not reward confident language unless the evidence supports it.
Do not invent facts or use outside knowledge.

Return a structured evaluation.

INPUT EVIDENCE:
{json.dumps(evidence, indent=2, default=str)}
"""

    result = structured_model.invoke(prompt)

    return result.model_dump(mode="json")
