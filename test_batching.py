
import pytest

from app.services.batching import create_analysis_batches


def test_empty_postings_return_no_batches():
    assert create_analysis_batches([], 50) == []


def test_postings_smaller_than_batch_size():
    postings = [{"posting_id": str(i)} for i in range(10)]

    batches = create_analysis_batches(postings, 50)

    assert len(batches) == 1
    assert len(batches[0]) == 10


def test_postings_are_split_into_expected_batches():
    postings = [{"posting_id": str(i)} for i in range(120)]

    batches = create_analysis_batches(postings, 50)

    assert [len(batch) for batch in batches] == [50, 50, 20]


def test_exact_batch_size():
    postings = [{"posting_id": str(i)} for i in range(100)]

    batches = create_analysis_batches(postings, 50)

    assert [len(batch) for batch in batches] == [50, 50]


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size_raises_error(batch_size):
    with pytest.raises(ValueError):
        create_analysis_batches([], batch_size)


def test_batching_preserves_all_postings():
    postings = [{"posting_id": str(i)} for i in range(225)]

    batches = create_analysis_batches(postings, 50)

    flattened = [
        posting
        for batch in batches
        for posting in batch
    ]

    assert flattened == postings

def test_more_than_200_postings_are_split_correctly():
    postings = [
        {"posting_id": str(i)}
        for i in range(201)
    ]

    batches = create_analysis_batches(postings, 50)

    assert len(batches) == 5
    assert [len(batch) for batch in batches] == [
        50, 50, 50, 50, 1
    ]

    flattened = [
        posting
        for batch in batches
        for posting in batch
    ]

    assert flattened == postings
    assert all(len(batch) <= 50 for batch in batches)