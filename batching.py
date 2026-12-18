
from typing import Any


def create_analysis_batches(
    postings: list[dict[str, Any]],
    batch_size: int,
) -> list[list[dict[str, Any]]]:
    """
    Split job postings into batches for market analysis.
    """

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if not postings:
        return []

    return [
        postings[index:index + batch_size]
        for index in range(0, len(postings), batch_size)
    ]
