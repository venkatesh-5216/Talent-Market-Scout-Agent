import pytest
from pydantic import ValidationError
from datetime import datetime, timezone
import json
from unittest.mock import Mock
import httpx
from app.tools.job_search import fetch_adzuna_page

from app.tools.job_search import JobSearchInput
from types import SimpleNamespace

from app.tools.job_search import (
    JobSearchInput,
    normalize_adzuna_posting,
    parse_posted_date,
)


def test_job_search_input_accepts_valid_values():
    search = JobSearchInput(
        query="Python Developer",
        location="Bengaluru",
        results_per_page=20,
        page=1,
    )

    assert search.query == "Python Developer"
    assert search.location == "Bengaluru"
    assert search.results_per_page == 20


def test_job_search_input_rejects_invalid_page():
    from pydantic import ValidationError

    try:
        JobSearchInput(
            query="Python Developer",
            location="Bengaluru",
            page=0,
        )
    except ValidationError:
        pass
    else:
        raise AssertionError("Expected validation error")


def test_normalize_adzuna_posting():
    item = {
        "id": 12345,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
        "description": "Python backend development",
        "redirect_url": "https://example.com/job/12345",
        "created": "2026-12-12T10:00:00Z",
        "salary_min": 500000,
        "salary_max": 800000,
    }

    posting = normalize_adzuna_posting(item)

    assert posting["posting_id"] == "12345"
    assert posting["title"] == "Python Developer"
    assert posting["company"] == "Example Ltd"
    assert posting["salary_min"] == 500000
    assert posting["source_name"] == "Adzuna"

def test_job_search_input_rejects_blank_query():
    with pytest.raises(ValidationError):
        JobSearchInput(
            query="   ",
            location="Bengaluru",
        )


def test_job_search_input_rejects_blank_location():
    with pytest.raises(ValidationError):
        JobSearchInput(
            query="Python Developer",
            location="   ",
        )


def test_job_search_input_strips_whitespace():
    search = JobSearchInput(
        query="  Python Developer  ",
        location="  Bengaluru  ",
    )

    assert search.query == "Python Developer"
    assert search.location == "Bengaluru"

def test_normalize_adzuna_posting_rejects_negative_salary():
    item = {
        "id": 123,
        "salary_min": -500000,
        "salary_max": 800000,
    }

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


def test_normalize_adzuna_posting_rejects_inverted_salary_range():
    item = {
        "id": 123,
        "salary_min": 900000,
        "salary_max": 500000,
    }

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("salary_min", "not-a-number"),
        ("salary_max", "invalid"),
    ],
)
def test_normalize_adzuna_posting_rejects_non_numeric_salary(field, value):
    item = {
        "id": 12345,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
        "salary_min": 500000,
        "salary_max": 800000,
    }

    item[field] = value

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("salary_min", "NaN"),
        ("salary_max", "NaN"),
        ("salary_min", "Infinity"),
        ("salary_max", "Infinity"),
        ("salary_min", "-Infinity"),
        ("salary_max", "-Infinity"),
    ],
)
def test_normalize_adzuna_posting_rejects_non_finite_salary(field, value):
    item = {
        "id": 12345,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
        "salary_min": 500000,
        "salary_max": 800000,
    }

    item[field] = value

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)



@pytest.mark.parametrize(
    "posting_id",
    [None, "", "   "],
)
def test_normalize_adzuna_posting_rejects_missing_id(posting_id):
    item = {
        "id": posting_id,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
    }

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


@pytest.mark.parametrize(
    "title",
    [None, "", "   "],
)
def test_normalize_adzuna_posting_rejects_missing_title(title):
    item = {
        "id": 12345,
        "title": title,
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
    }

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


def test_normalize_adzuna_posting_allows_missing_company_and_location():
    item = {
        "id": 12345,
        "title": "Python Developer",
    }

    posting = normalize_adzuna_posting(item)

    assert posting["company"] == "Unknown company"
    assert posting["location"] == "Unknown location"


@pytest.mark.parametrize(
    "field",
    ["company", "location"],
)
def test_normalize_adzuna_posting_rejects_malformed_nested_fields(field):
    item = {
        "id": 12345,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
    }

    item[field] = "invalid-data"

    with pytest.raises(ValueError):
        normalize_adzuna_posting(item)


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "not-a-date",
        12345,
    ],
)
def test_parse_posted_date_returns_none_for_invalid_dates(value):
    assert parse_posted_date(value) is None


def test_parse_posted_date_converts_date_to_utc():
    result = parse_posted_date("2026-12-12T15:00:00+05:30")

    assert result == datetime(
        2026, 12, 12, 9, 30, tzinfo=timezone.utc
    )


@pytest.mark.parametrize(
    ("created", "expected_counter"),
    [
        ("2020-01-01T00:00:00Z", "excluded_old"),
        (None, "excluded_undated"),
    ],
)
def test_search_jobs_deduplicates_before_date_filtering(
    monkeypatch,
    created,
    expected_counter,
):
    from app.tools import job_search

    settings = SimpleNamespace(
        ADZUNA_APP_ID="test-id",
        ADZUNA_APP_KEY="test-key",
        ADZUNA_BASE_URL="https://api.adzuna.com/v1/api",
        ADZUNA_COUNTRY="in",
        REQUEST_TIMEOUT_SECONDS=10,
    )

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: settings,
    )

    duplicate_posting = {
        "id": 12345,
        "title": "Python Developer",
        "created": created,
    }

    pages = {
        1: {"count": 2, "results": [duplicate_posting]},
        2: {"count": 2, "results": [duplicate_posting]},
        3: {"count": 2, "results": []},
    }

    def fake_fetch_adzuna_page(client, url, params, page):
        return pages[page]

    monkeypatch.setattr(
        job_search,
        "fetch_adzuna_page",
        fake_fetch_adzuna_page,
    )

    result = job_search.search_jobs.invoke(
        {
            "query": "Python Developer",
            "location": "Bengaluru",
            "results_per_page": 1,
            "target_postings": 5,
            "date_range_days": 30,
        }
    )

    assert result["returned_count"] == 0
    assert result[expected_counter] == 1
    assert result["pages_fetched"] == 3


def test_search_jobs_preserves_posting_validation_errors(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from app.tools import job_search

    settings = SimpleNamespace(
        ADZUNA_APP_ID="test-id",
        ADZUNA_APP_KEY="test-key",
        ADZUNA_BASE_URL="https://api.adzuna.com/v1/api",
        ADZUNA_COUNTRY="in",
        REQUEST_TIMEOUT_SECONDS=10,
    )

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: settings,
    )

    posting = {
        "id": 12345,
        "title": "Python Developer",
        "company": {"display_name": "Example Ltd"},
        "location": {"display_name": "Bengaluru"},
        "created": datetime.now(timezone.utc).isoformat(),
        "salary_min": "invalid-salary",
        "salary_max": 800000,
    }

    monkeypatch.setattr(
        job_search,
        "fetch_adzuna_page",
        lambda client, url, params, page: {
            "count": 1,
            "results": [posting],
        },
    )

    with pytest.raises(
        ValueError,
        match="invalid salary values",
    ):
        job_search.search_jobs.invoke(
            {
                "query": "Python Developer",
                "location": "Bengaluru",
                "results_per_page": 1,
                "target_postings": 5,
                "date_range_days": 30,
            }
        )


def test_fetch_adzuna_page_rejects_invalid_json():
    client = Mock()
    response = Mock()

    response.json.side_effect = json.JSONDecodeError(
        "Invalid JSON",
        "invalid",
        0,
    )

    client.get.return_value = response

    with pytest.raises(RuntimeError, match="invalid JSON"):
        fetch_adzuna_page(
            client,
            "https://example.com/search/1",
            {},
            1,
        )


def test_fetch_adzuna_page_rejects_non_dictionary_response():
    client = Mock()
    response = Mock()

    response.json.return_value = ["unexpected", "data"]
    client.get.return_value = response

    with pytest.raises(RuntimeError, match="unexpected response format"):
        fetch_adzuna_page(
            client,
            "https://example.com/search/1",
            {},
            1,
        )


def test_fetch_adzuna_page_rejects_invalid_results_field():
    client = Mock()
    response = Mock()

    response.json.return_value = {
        "count": 10,
        "results": "invalid",
    }
    client.get.return_value = response

    with pytest.raises(RuntimeError, match="invalid results list"):
        fetch_adzuna_page(
            client,
            "https://example.com/search/1",
            {},
            1,
        )


def test_fetch_adzuna_page_retries_after_429(monkeypatch):
    from types import SimpleNamespace
    from app.tools import job_search

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: SimpleNamespace(
            ADZUNA_MAX_RETRIES=2,
            ADZUNA_RETRY_BASE_SECONDS=1.0,
        ),
    )

    sleep_mock = Mock()
    monkeypatch.setattr(job_search.time, "sleep", sleep_mock)

    rate_limited = Mock()
    rate_limited.status_code = 429
    rate_limited.headers = {"Retry-After": "2"}

    success = Mock()
    success.json.return_value = {"count": 1, "results": []}

    client = Mock()
    client.get.side_effect = [
        httpx.HTTPStatusError(
            "Rate limited",
            request=Mock(),
            response=rate_limited,
        ),
        success,
    ]

    result = job_search.fetch_adzuna_page(
        client,
        "https://example.com/search/1",
        {},
        1,
    )

    assert result == {"count": 1, "results": []}
    assert client.get.call_count == 2
    sleep_mock.assert_called_once_with(2.0)


def test_fetch_adzuna_page_retries_after_server_error(monkeypatch):
    from types import SimpleNamespace
    from app.tools import job_search

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: SimpleNamespace(
            ADZUNA_MAX_RETRIES=2,
            ADZUNA_RETRY_BASE_SECONDS=1.0,
        ),
    )

    sleep_mock = Mock()
    monkeypatch.setattr(job_search.time, "sleep", sleep_mock)

    server_error = Mock()
    server_error.status_code = 503
    server_error.headers = {}

    success = Mock()
    success.json.return_value = {"count": 1, "results": []}

    client = Mock()
    client.get.side_effect = [
        httpx.HTTPStatusError(
            "Service unavailable",
            request=Mock(),
            response=server_error,
        ),
        success,
    ]

    result = job_search.fetch_adzuna_page(
        client,
        "https://example.com/search/1",
        {},
        1,
    )

    assert result["count"] == 1
    assert client.get.call_count == 2
    sleep_mock.assert_called_once_with(1.0)


def test_fetch_adzuna_page_stops_after_retry_limit(monkeypatch):
    from types import SimpleNamespace
    from app.tools import job_search

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: SimpleNamespace(
            ADZUNA_MAX_RETRIES=2,
            ADZUNA_RETRY_BASE_SECONDS=1.0,
        ),
    )

    sleep_mock = Mock()
    monkeypatch.setattr(job_search.time, "sleep", sleep_mock)

    rate_limited = Mock()
    rate_limited.status_code = 429
    rate_limited.headers = {}

    client = Mock()
    client.get.side_effect = httpx.HTTPStatusError(
        "Rate limited",
        request=Mock(),
        response=rate_limited,
    )

    with pytest.raises(httpx.HTTPStatusError):
        job_search.fetch_adzuna_page(
            client,
            "https://example.com/search/1",
            {},
            1,
        )

    assert client.get.call_count == 3
    assert sleep_mock.call_count == 2


def test_fetch_adzuna_page_does_not_retry_client_errors(monkeypatch):
    from types import SimpleNamespace
    from app.tools import job_search

    monkeypatch.setattr(
        job_search,
        "get_settings",
        lambda: SimpleNamespace(
            ADZUNA_MAX_RETRIES=2,
            ADZUNA_RETRY_BASE_SECONDS=1.0,
        ),
    )

    sleep_mock = Mock()
    monkeypatch.setattr(job_search.time, "sleep", sleep_mock)

    bad_request = Mock()
    bad_request.status_code = 400
    bad_request.headers = {}

    client = Mock()
    client.get.side_effect = httpx.HTTPStatusError(
        "Bad request",
        request=Mock(),
        response=bad_request,
    )

    with pytest.raises(httpx.HTTPStatusError):
        job_search.fetch_adzuna_page(
            client,
            "https://example.com/search/1",
            {},
            1,
        )

    client.get.assert_called_once()
    sleep_mock.assert_not_called()
