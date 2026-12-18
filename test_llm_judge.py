
from evaluations.llm_judge import _build_posting_sample


def test_posting_sample_prioritizes_cited_evidence():
    postings = [
        {
            "posting_id": "job-1",
            "title": "Python Developer",
            "company": "Company A",
            "location": "Bengaluru",
            "description": "Backend development",
        },
        {
            "posting_id": "job-2",
            "title": "Java Developer",
            "company": "Company B",
            "location": "Bengaluru",
            "description": "Java development",
        },
        {
            "posting_id": "job-3",
            "title": "Backend Engineer",
            "company": "Company C",
            "location": "Bengaluru",
            "description": "API development",
        },
    ]

    brief = {
        "insights": [
            {
                "evidence_posting_ids": ["job-3"],
            }
        ]
    }

    result = _build_posting_sample(
        eligible_postings=postings,
        final_brief=brief,
        limit=2,
    )

    assert [item["posting_id"] for item in result] == [
        "job-3",
        "job-1",
    ]


def test_posting_sample_respects_limit():
    postings = [
        {
            "posting_id": f"job-{index}",
            "title": "Backend Developer",
            "company": "Company",
            "location": "Bengaluru",
            "description": "Backend development",
        }
        for index in range(30)
    ]

    result = _build_posting_sample(
        eligible_postings=postings,
        final_brief={"insights": []},
        limit=20,
    )

    assert len(result) == 20


def test_posting_descriptions_are_truncated():
    postings = [
        {
            "posting_id": "job-1",
            "title": "Backend Developer",
            "company": "Company",
            "location": "Bengaluru",
            "description": "x" * 2000,
        }
    ]

    result = _build_posting_sample(
        eligible_postings=postings,
        final_brief={"insights": []},
    )

    assert len(result[0]["description"]) == 1000
