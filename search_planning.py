
from typing import Any


TITLE_VARIATIONS = {
    "developer": ["Engineer", "Programmer"],
    "engineer": ["Developer", "Programmer"],
    "programmer": ["Developer", "Engineer"],
    "backend": ["back-end"],
    "back-end": ["backend"],
    "frontend": ["front-end"],
    "front-end": ["frontend"],
}


def broaden_search_plan(
    search_plan: dict[str, Any],
    search_attempt: int,
) -> dict[str, Any]:
    """
    Broaden the search plan without changing its target market.

    search_attempt:
        1 = first retry
        2 = second retry
    """

    if search_attempt not in (1, 2):
        raise ValueError(
            "search_attempt must be 1 or 2."
        )

    plan = dict(search_plan)
    titles = list(plan["search_titles"])

    candidates = []

    for title in titles:
        words = title.split()

        for index, word in enumerate(words):
            variations = TITLE_VARIATIONS.get(
                word.lower(), []
            )

            for variation in variations:
                modified = words.copy()
                modified[index] = variation
                candidates.append(" ".join(modified))

    for candidate in candidates:
        if candidate not in titles:
            titles.append(candidate)

    plan["search_titles"] = titles

    plan["date_range_days"] = min(
        365,
        max(
            plan.get("date_range_days", 30),
            30 * (search_attempt + 1),
        ),
    )

    return plan

import math


def calculate_additional_target(
    retrieved_count: int,
    relevant_count: int,
    minimum_required: int,
    max_additional: int = 100,
) -> int:
    """
    Estimate how many additional raw postings to retrieve.

    Uses the observed relevance rate to estimate the raw
    postings needed to reach the minimum relevant count.

    The result is capped to prevent excessive retrieval.
    """

    if retrieved_count < 0:
        raise ValueError("retrieved_count cannot be negative.")

    if relevant_count < 0:
        raise ValueError("relevant_count cannot be negative.")

    if relevant_count > retrieved_count:
        raise ValueError(
            "relevant_count cannot exceed retrieved_count."
        )

    if minimum_required < 1:
        raise ValueError("minimum_required must be positive.")

    if max_additional < 1:
        raise ValueError("max_additional must be positive.")

    deficit = minimum_required - relevant_count

    if deficit <= 0:
        return 0

    if retrieved_count == 0 or relevant_count == 0:
        return max_additional

    relevance_rate = relevant_count / retrieved_count

    estimated_needed = math.ceil(
        deficit / relevance_rate
    )

    return min(estimated_needed, max_additional)