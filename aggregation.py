
from decimal import Decimal

from app.schemas.analysis import (
    MarketInsight,
    SalaryStatistics,
    SkillObservation,
)
from app.services.salary_analysis import calculate_percentile


CONFIDENCE_RANK = {
    "low": 1,
    "medium": 2,
    "high": 3,
}


def normalize_skill_name(skill: str) -> str:
    """Normalize known skill aliases to a canonical name."""

    normalized = skill.strip().casefold()

    aliases = {
        "postgres": "postgresql",
        "postgresql": "postgresql",
    }

    return aliases.get(normalized, normalized)


def aggregate_skill_observations(
    batch_results: list[dict],
) -> list[SkillObservation]:
    """Merge skill observations across batches using distinct posting IDs."""

    skill_evidence: dict[str, set[str]] = {}

    for batch in batch_results:
        for observation in batch.get("skill_observations", []):
            if isinstance(observation, dict):
                skill = observation.get("skill", "")
                posting_ids = observation.get("evidence_posting_ids", [])
            else:
                skill = observation.skill
                posting_ids = observation.evidence_posting_ids

            normalized_skill = normalize_skill_name(skill)

            if not normalized_skill:
                continue

            if normalized_skill not in skill_evidence:
                skill_evidence[normalized_skill] = set()

            skill_evidence[normalized_skill].update(
                str(posting_id)
                for posting_id in posting_ids
                if posting_id is not None and str(posting_id).strip()
            )

    return [
        SkillObservation(
            skill={
                "postgresql": "PostgreSQL",
            }.get(skill, skill),
            evidence_posting_ids=sorted(posting_ids),
        )
        for skill, posting_ids in sorted(skill_evidence.items())
    ]


def aggregate_salary_observations(
    batch_results: list[dict],
    currency: str,
    period: str,
) -> SalaryStatistics:
    """Calculate market-wide salary statistics from individual observations."""

    salaries_by_posting: dict[str, Decimal] = {}

    for batch in batch_results:
        for observation in batch.get("salary_observations", []):
            if isinstance(observation, dict):
                posting_id = observation.get("posting_id")
                salary = observation.get("salary")
                observation_currency = observation.get("currency")
                observation_period = observation.get("period")
            else:
                posting_id = observation.posting_id
                salary = observation.salary
                observation_currency = observation.currency
                observation_period = observation.period

            if not posting_id or not str(posting_id).strip():
                continue

            if observation_currency != currency:
                continue

            if observation_period != period:
                continue

            salary = Decimal(str(salary))

            if not salary.is_finite() or salary < 0:
                continue

            salaries_by_posting.setdefault(str(posting_id), salary)

    salaries = list(salaries_by_posting.values())

    return SalaryStatistics(
        median=calculate_percentile(salaries, Decimal("0.50")),
        lower_quartile=calculate_percentile(salaries, Decimal("0.25")),
        upper_quartile=calculate_percentile(salaries, Decimal("0.75")),
        currency=currency,
        period=period,
        disclosed_salary_count=len(salaries),
    )


def aggregate_demand_observations(
    batch_results: list[dict],
    total_sample_size: int,
) -> list[MarketInsight]:
    """Merge identical demand claims and consolidate their evidence."""

    aggregated: dict[tuple[str, str], dict] = {}

    for batch in batch_results:
        for observation in batch.get("demand_observations", []):
            if isinstance(observation, dict):
                claim = observation.get("claim", "")
                confidence = observation.get("confidence", "low")
                explanation = observation.get("explanation", "")
                posting_ids = observation.get("evidence_posting_ids", [])
            else:
                claim = observation.claim
                confidence = observation.confidence
                explanation = observation.explanation
                posting_ids = observation.evidence_posting_ids

            claim = claim.strip()
            explanation = explanation.strip()

            if not claim:
                continue

            key = (claim.casefold(), explanation.casefold())

            if key not in aggregated:
                aggregated[key] = {
                    "claim": claim,
                    "confidence": confidence,
                    "explanation": explanation,
                    "evidence": set(),
                }
            else:
                current_confidence = aggregated[key]["confidence"]

                if CONFIDENCE_RANK.get(
                    confidence, 0
                ) > CONFIDENCE_RANK.get(current_confidence, 0):
                    aggregated[key]["confidence"] = confidence

            aggregated[key]["evidence"].update(
                str(posting_id)
                for posting_id in posting_ids
                if posting_id is not None and str(posting_id).strip()
            )

    results = []

    for item in aggregated.values():
        evidence = sorted(item["evidence"])

        results.append(
            MarketInsight(
                claim=item["claim"],
                confidence=item["confidence"],
                posting_count=len(evidence),
                sample_size=total_sample_size,
                evidence_posting_ids=evidence,
                explanation=item["explanation"],
            )
        )

    return results


def aggregate_batch_results(
    batch_results: list[dict],
    total_sample_size: int,
    currency: str,
    period: str,
) -> dict:
    """Combine all batch analyses into consolidated market results."""

    demand_observations = aggregate_demand_observations(
        batch_results=batch_results,
        total_sample_size=total_sample_size,
    )

    skill_observations = aggregate_skill_observations(
        batch_results=batch_results,
    )

    salary_statistics = aggregate_salary_observations(
        batch_results=batch_results,
        currency=currency,
        period=period,
    )

    limitations = sorted({
        limitation
        for batch in batch_results
        for limitation in batch.get("limitations", [])
    })

    return {
        "demand_observations": demand_observations,
        "skill_observations": skill_observations,
        "salary_statistics": salary_statistics,
        "limitations": limitations,
        "analyzed_posting_count": total_sample_size,
    }
