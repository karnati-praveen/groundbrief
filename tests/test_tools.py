"""Adzuna client and the search_jobs tool, with a fake HTTP session (no network, no keys)."""

import pytest
import requests

from scout.tools import AdzunaClient, AdzunaError, clean_job_url, make_search_jobs_tool, parse_posting, redact
from tests.fakes import FakeAdzunaSession, FakeResponse, adzuna_result, bangalore_results, timeout_error


def client(session, **kwargs):
    sleeps = []
    c = AdzunaClient("test-id", "test-key", session=session, sleep=sleeps.append, **kwargs)
    return c, sleeps


def search(c, **kwargs):
    args = {"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "max_results": 50}
    return c.search(**{**args, **kwargs})


def test_parse_posting_normalises_fields():
    raw = adzuna_result(1, title="<strong>Data</strong> Analyst", salary_min="600000", salary_max=None, predicted=True)
    p = parse_posting(raw, "in", "Data Analyst")
    assert p["title"] == "Data Analyst"
    assert p["salary_min"] == 600000.0 and p["salary_max"] is None
    assert p["salary_is_predicted"] is True and p["currency"] == "INR"
    assert parse_posting({"title": "no id"}, "in", "q") is None


def test_job_links_lose_the_tracking_parameters_that_carry_the_app_id():
    # Adzuna's redirect links end in utm_source=<app id>; outputs must never contain it.
    raw = adzuna_result(1)
    raw["redirect_url"] = "https://www.adzuna.in/details/6001461608?utm_medium=api&utm_source=SECRETAPPID"
    p = parse_posting(raw, "in", "Data Analyst")
    assert p["url"] == "https://www.adzuna.in/details/6001461608"
    assert "SECRETAPPID" not in p["url"]
    # Other parameters are kept; a link without parameters is unchanged.
    assert clean_job_url("https://x.test/land/ad/1?se=abc&utm_source=id&v=2") == "https://x.test/land/ad/1?se=abc&v=2"
    assert clean_job_url("https://x.test/job/1") == "https://x.test/job/1"
    assert clean_job_url("") == ""


def test_pages_until_max_results_with_constant_page_size():
    session = FakeAdzunaSession(default=bangalore_results(120))
    c, _ = client(session)
    result = search(c, max_results=100)
    assert len(result["postings"]) == 100 and result["errors"] == [] and result["total_available"] == 120
    assert [params["results_per_page"] for _, params in session.calls] == [50, 50]
    assert session.calls[0][1]["title_only"] == "Data Analyst" and session.calls[0][1]["where"] == "Bangalore"


def test_every_posting_on_a_fetched_page_is_kept():
    # Asking for 30 still costs a full page of 50: keep all 50 rather than throw 20 away.
    session = FakeAdzunaSession(default=bangalore_results(120))
    c, _ = client(session)
    result = search(c, max_results=30)
    assert len(session.calls) == 1 and len(result["postings"]) == 50


def test_stops_when_last_page_is_short():
    session = FakeAdzunaSession(default=bangalore_results(30))
    c, _ = client(session)
    assert len(search(c, max_results=100)["postings"]) == 30
    assert len(session.calls) == 1


def test_rate_limit_is_retried_with_retry_after():
    session = FakeAdzunaSession(
        default=bangalore_results(10),
        script=[FakeResponse(429, headers={"Retry-After": "3"}), FakeResponse(503)],
    )
    c, sleeps = client(session)
    result = search(c)
    assert len(result["postings"]) == 10 and result["errors"] == []
    assert sleeps == [3.0, 4.0]  # Retry-After honoured, then exponential backoff (2 * 2**1)


def test_timeouts_give_up_without_raising():
    session = FakeAdzunaSession(script=[timeout_error()] * 4)
    c, sleeps = client(session, max_retries=3)
    result = search(c)
    assert result["postings"] == [] and result["fatal"] is False
    assert "timed out" in result["errors"][0]
    assert len(sleeps) == 3


def test_bad_credentials_are_fatal_and_not_retried():
    session = FakeAdzunaSession(script=[FakeResponse(401, text="Unauthorised")])
    c, sleeps = client(session)
    result = search(c)
    assert result["fatal"] is True and "ADZUNA_APP_ID" in result["errors"][0]
    assert sleeps == [] and len(session.calls) == 1


def test_other_client_errors_are_not_retried():
    session = FakeAdzunaSession(script=[FakeResponse(400, text="bad where")])
    c, sleeps = client(session)
    result = search(c)
    assert result["fatal"] is False and "HTTP 400" in result["errors"][0] and sleeps == []


def test_invalid_json_is_reported():
    session = FakeAdzunaSession(script=[FakeResponse(200, payload=ValueError("not json"))])
    c, _ = client(session)
    assert "not valid JSON" in search(c)["errors"][0]


def test_keys_never_appear_in_error_messages():
    leaky = requests.ConnectionError("HTTPSConnectionPool: /v1/api/jobs/in/search/1?app_id=test-id&app_key=test-key failed")
    session = FakeAdzunaSession(script=[leaky] * 4)
    c, _ = client(session)
    message = search(c)["errors"][0]
    assert "test-key" not in message and "test-id" not in message and "app_key=***" in message
    assert redact("?app_id=abc&app_key=def") == "?app_id=***&app_key=***"


def test_missing_credentials_fail_clearly():
    with pytest.raises(AdzunaError) as err:
        AdzunaClient("", "")
    assert err.value.fatal and "ADZUNA_APP_ID" in str(err.value)


def test_tool_returns_errors_as_data_and_never_raises():
    def missing_keys():
        return AdzunaClient("", "")

    tool = make_search_jobs_tool(missing_keys)
    result = tool.invoke({"title": "Data Analyst", "country": "in"})
    assert result["postings"] == [] and result["fatal"] is True

    bad_country = tool.invoke({"title": "Data Analyst", "country": "zz"})
    assert "Unsupported" in bad_country["errors"][0]


def test_tool_exposes_a_schema_for_the_model():
    tool = make_search_jobs_tool(lambda: None)
    assert tool.name == "search_jobs"
    assert set(tool.args) == {"title", "country", "where", "max_days_old", "max_results"}


def test_tool_clamps_arguments():
    session = FakeAdzunaSession(default=bangalore_results(5))
    c, _ = client(session)
    tool = make_search_jobs_tool(lambda: c)
    tool.invoke({"title": "Data Analyst", "country": "IN", "max_days_old": 5000, "max_results": 9999})
    params = session.calls[0][1]
    assert params["max_days_old"] == 90 and params["results_per_page"] == 50
