from app.schemas.analysis import SkillObservation, SalaryRecommendation,SalaryStatistics
from app.schemas.reports import MarketBrief
from decimal import Decimal
from app.schemas.analysis import SalaryRecommendation, SalaryStatistics

def calculate_salary_disclosure_rate(
    disclosed_salary_count: int,
    analyzed_posting_count: int,
) -> float:
    """Calculate the percentage of analyzed postings with disclosed salaries."""

    if disclosed_salary_count < 0:
        raise ValueError("Disclosed salary count cannot be negative.")

    if analyzed_posting_count < 0:
        raise ValueError("Analyzed posting count cannot be negative.")

    if disclosed_salary_count > analyzed_posting_count:
        raise ValueError(
            "Disclosed salary count cannot exceed analyzed posting count."
        )

    if analyzed_posting_count == 0:
        return 0.0

    return round(
        (disclosed_salary_count / analyzed_posting_count) * 100,
        2,
    )

def rank_skills(
    skill_observations: list[SkillObservation],
    limit: int = 5,
) -> list[str]:
    """Rank skills by the number of distinct postings mentioning them."""

    if limit < 1:
        raise ValueError("Skill ranking limit must be at least 1.")

    skill_evidence: dict[str, tuple[str, set[str]]] = {}

    for observation in skill_observations:
        skill = observation.skill.strip()

        if not skill:
            continue

        normalized_skill = skill.casefold()

        if normalized_skill not in skill_evidence:
           skill_evidence[normalized_skill] = (skill, set())

        skill_evidence[normalized_skill][1].update(
            posting_id.strip()
            for posting_id in observation.evidence_posting_ids
            if posting_id and posting_id.strip()
    )

    ranked_skills = sorted(
    skill_evidence.items(),
    key=lambda item: (
        -len(item[1][1]),
        item[0],
    ),
)

    return [
        details[0]
        for _, details in ranked_skills[:limit]
    ]
from app.schemas.analysis import SalaryRecommendation, SalaryStatistics


def build_salary_recommendation(
    salary_statistics: SalaryStatistics,
) -> SalaryRecommendation:
    """Build a recommended salary band from the middle 50% of salaries."""

    minimum = salary_statistics.lower_quartile
    maximum = salary_statistics.upper_quartile

    if minimum is not None and maximum is not None:
        if minimum > maximum:
            raise ValueError(
                "Lower quartile cannot exceed upper quartile."
            )

    return SalaryRecommendation(
        minimum=minimum,
        maximum=maximum,
        currency=salary_statistics.currency,
        period=salary_statistics.period,
        evidence_count=salary_statistics.disclosed_salary_count,
    )


def _format_salary(value: Decimal) -> str:
    """Format a salary value with thousands separators."""
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def render_markdown_report(brief: MarketBrief) -> str:
    """
    Render a validated MarketBrief as a readable Markdown report.
    """

    sections: list[str] = []

    # 1. Market Summary
    sections.append(
        f"# Talent Market Scout Report\n\n"
        f"## Market Summary\n\n"
        f"{brief.summary}\n"
    )

    # 2. Demand and Market Insights
    sections.append("## Demand & Market Insights\n")

    if brief.insights:
        for index, insight in enumerate(brief.insights, start=1):
            sections.append(
                f"### {index}. {insight.claim}\n\n"
                f"- **Confidence:** {insight.confidence.title()}\n"
                f"- **Posting count:** {insight.posting_count}\n"
                f"- **Sample size:** {insight.sample_size}\n"
                f"- **Explanation:** {insight.explanation}\n"
            )
    else:
        sections.append(
            "No reliable market insights were generated from the available data.\n"
        )

    # 3. Compensation Analysis
    sections.append("## Compensation Analysis\n")

    salary = brief.recommendations.salary_band

    sections.append(
        f"- **Salary disclosure rate:** "
        f"{brief.salary_disclosure_rate:.2f}%\n"
    )

    if salary.minimum is not None and salary.maximum is not None:
        sections.append(
            f"- **Suggested salary range:** "
            f"{salary.currency} {_format_salary(salary.minimum)} – "
            f"{salary.currency} {_format_salary(salary.maximum)} "
            f"({salary.period})\n"
        )
    else:
        sections.append(
            "- **Suggested salary range:** Not available due to "
            "insufficient valid salary data.\n"
        )

    sections.append(
        f"- **Salary evidence count:** {salary.evidence_count}\n"
    )

    # 4. Most Requested Skills
    sections.append("## Most Requested Skills\n")

    skills = brief.recommendations.top_skills

    if skills:
        sections.extend(f"- {skill}\n" for skill in skills)
    else:
        sections.append(
            "No sufficiently supported skills were identified.\n"
        )

    # 5. Hiring Recommendations
    sections.append(
        "## Hiring Recommendations\n\n"
        f"- **Suggested job title:** "
        f"{brief.recommendations.suggested_job_title}\n"
    )

    if skills:
        sections.append(
            "- **Priority skills:** " + ", ".join(skills) + "\n"
        )

    # 6. Hiring Outlook
    sections.append(
        "## Hiring Outlook\n\n"
        f"**{brief.hiring_outlook}**\n\n"
        f"{brief.hiring_outlook_reason}\n"
    )

    # 7. Research Notes and Limitations
    notes = brief.run_notes

    sections.append(
        "## Research Notes & Limitations\n\n"
        f"- **Postings analyzed:** {notes.postings_analyzed}\n"
        f"- **Search attempts:** {notes.search_attempts}\n"
    )

    sections.append("### Questions Asked\n")

    if notes.questions_asked:
        sections.extend(
            f"- {question}\n"
            for question in notes.questions_asked
        )
    else:
        sections.append("No clarification questions were required.\n")

    sections.append("### Answers Given\n")

    if notes.answers_given:
        sections.extend(
            f"- **{question}:** {answer}\n"
            for question, answer in notes.answers_given.items()
        )
    else:
        sections.append("No clarification answers were recorded.\n")

    sections.append("### Assumptions\n")

    if notes.assumptions:
        sections.extend(
            f"- {assumption}\n"
            for assumption in notes.assumptions
        )
    else:
        sections.append("No additional assumptions recorded.\n")

    sections.append("### Limitations\n")

    if notes.limitations:
        sections.extend(
            f"- {limitation}\n"
            for limitation in notes.limitations
        )
    else:
        sections.append("No additional limitations recorded.\n")

    return "\n".join(sections).strip() + "\n"
