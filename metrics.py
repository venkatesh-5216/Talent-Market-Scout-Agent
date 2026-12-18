
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import ValidationError

from app.schemas.reports import MarketBrief
from app.services.aggregation import normalize_skill_name
from app.services.salary_analysis import calculate_percentile

def _to_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None

    if not result.is_finite():
        return None

    return result

def _get_field(item: Any, field: str, default=None):
    if isinstance(item, dict):
        return item.get(field, default)
    return getattr(item, field, default)

def _build_result(checks: list[dict]) -> dict:
    total = len(checks)
    passed = sum(check["passed"] for check in checks)

    return {
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": total - passed,
        "score": round(passed / total * 100, 2) if total else 0.0,
        "passed": total > 0 and passed == total,
        "checks": checks,
    }

def evaluate_report(
    final_brief: dict[str, Any],
    eligible_postings: list[dict[str, Any]],
    aggregated_results: dict[str, Any],
    batch_results: list[dict[str, Any]],
) -> dict:
    """Evaluate report correctness against the source evidence."""

    checks = []

    if not eligible_postings:
        return _build_result([{
            "name": "non_empty_evidence",
            "passed": False,
            "details": (
                "Cannot pass evaluation without eligible job postings."
            ),
        }])

    def record(name: str, passed: bool, details: str) -> None:
        checks.append({
            "name": name,
            "passed": bool(passed),
            "details": details,
        })

    # 1. Validate the final report schema.
    try:
        brief = MarketBrief.model_validate(final_brief)
    except ValidationError as exc:
        record("report_schema", False, str(exc))
        return _build_result(checks)

    record(
        "report_schema",
        True,
        "Report satisfies the MarketBrief schema.",
    )

    expected_count = len(eligible_postings)

    # 2. Validate analyzed posting count.
    record(
        "posting_count",
        brief.run_notes.postings_analyzed == expected_count,
        f"Expected {expected_count}; got "
        f"{brief.run_notes.postings_analyzed}.",
    )

    # 3. Validate evidence references.
    valid_ids = {
        str(posting["posting_id"])
        for posting in eligible_postings
        if posting.get("posting_id") is not None
    }

    for index, insight in enumerate(brief.insights):
        evidence_ids = set(insight.evidence_posting_ids)
        invalid_ids = evidence_ids - valid_ids

        record(
            f"insight_{index}_evidence",
            not invalid_ids,
            (
                "All evidence IDs exist."
                if not invalid_ids
                else f"Unknown IDs: {sorted(invalid_ids)}"
            ),
        )

        record(
            f"insight_{index}_posting_count",
            insight.posting_count == len(evidence_ids),
            f"Expected {len(evidence_ids)} from distinct evidence IDs; "
            f"got {insight.posting_count}.",
        )

        record(
            f"insight_{index}_sample_size",
            insight.sample_size == expected_count,
            f"Expected {expected_count}; got {insight.sample_size}.",
        )

    # 4. Validate skill evidence.
    skill_observations = aggregated_results.get(
        "skill_observations", []
    )

    invalid_skill_evidence = []

    for observation in skill_observations:
        skill = _get_field(observation, "skill", "")
        evidence_ids = _get_field(
            observation, "evidence_posting_ids", []
        )

        invalid_ids = set(map(str, evidence_ids)) - valid_ids

        if invalid_ids:
            invalid_skill_evidence.append({
                "skill": skill,
                "invalid_ids": sorted(invalid_ids),
            })

    record(
        "skill_evidence",
        not invalid_skill_evidence,
        (
            "All skill evidence IDs exist."
            if not invalid_skill_evidence
            else str(invalid_skill_evidence)
        ),
    )

    # 5. Recalculate salary statistics from individual batch
    # observations, deduplicating by posting ID.
    stats = aggregated_results.get("salary_statistics")

    if stats is None:
        record(
            "salary_statistics",
            False,
            "Aggregated salary statistics are missing.",
        )
        return _build_result(checks)

    currency = _get_field(stats, "currency")
    period = _get_field(stats, "period")

    salaries_by_posting = {}

    for batch in batch_results:
        for observation in batch.get("salary_observations", []):
            posting_id = _get_field(observation, "posting_id")
            salary = _to_decimal(_get_field(observation, "salary"))

            if not posting_id or salary is None or salary < 0:
                continue

            if _get_field(observation, "currency") != currency:
                continue

            if _get_field(observation, "period") != period:
                continue

            salaries_by_posting.setdefault(str(posting_id), salary)

    salaries = list(salaries_by_posting.values())

    expected_values = {
        "median": calculate_percentile(
            salaries, Decimal("0.50")
        ),
        "lower_quartile": calculate_percentile(
            salaries, Decimal("0.25")
        ),
        "upper_quartile": calculate_percentile(
            salaries, Decimal("0.75")
        ),
    }

    for field, expected in expected_values.items():
        actual = _to_decimal(_get_field(stats, field))

        record(
            f"salary_{field}",
            actual == expected,
            f"Expected {expected}; got {actual}.",
        )

    expected_salary_count = len(salaries)

    record(
        "salary_disclosed_count",
        _get_field(stats, "disclosed_salary_count")
        == expected_salary_count,
        f"Expected {expected_salary_count}; got "
        f"{_get_field(stats, 'disclosed_salary_count')}.",
    )

    # 6. Validate the recommended salary band.
    salary_band = brief.recommendations.salary_band

    record(
        "salary_band",
        (
            salary_band.minimum == expected_values["lower_quartile"]
            and salary_band.maximum == expected_values["upper_quartile"]
            and salary_band.currency == currency
            and salary_band.period == period
        ),
        "Salary band must match the independently calculated Q1–Q3.",
    )

    record(
        "salary_evidence_count",
        salary_band.evidence_count == expected_salary_count,
        f"Expected {expected_salary_count}; "
        f"got {salary_band.evidence_count}.",
    )

    # 7. Validate salary disclosure rate.
    expected_disclosure = (
        round(expected_salary_count / expected_count * 100, 2)
        if expected_count
        else 0.0
    )

    record(
        "salary_disclosure_rate",
        brief.salary_disclosure_rate == expected_disclosure,
        f"Expected {expected_disclosure}%; "
        f"got {brief.salary_disclosure_rate}%.",
    )

    # 8. Validate aggregate sample size.
    record(
        "aggregated_posting_count",
        aggregated_results.get("analyzed_posting_count")
        == expected_count,
        f"Expected {expected_count}; got "
        f"{aggregated_results.get('analyzed_posting_count')}.",
    )

    # 9. Validate the report's recommended skills against
    # the deterministic ranking of aggregated skill evidence.
    skill_evidence = {}

    for observation in skill_observations:
        skill = _get_field(observation, "skill", "").strip()
        evidence_ids = _get_field(
            observation, "evidence_posting_ids", []
        )

        if not skill:
            continue

        normalized_skill = skill.casefold()

        if normalized_skill not in skill_evidence:
            skill_evidence[normalized_skill] = (skill, set())

        skill_evidence[normalized_skill][1].update(
            posting_id.strip()
            for posting_id in map(str, evidence_ids)
            if posting_id and posting_id.strip()
        )

    ranked_skills = sorted(
        skill_evidence.items(),
        key=lambda item: (
            -len(item[1][1]),
            item[0],
        ),
    )

    expected_top_skills = [
        details[0]
        for _, details in ranked_skills[:5]
    ]

    record(
        "recommended_skills",
        brief.recommendations.top_skills == expected_top_skills,
        f"Expected {expected_top_skills}; got "
        f"{brief.recommendations.top_skills}.",
    )
    return _build_result(checks)