"""Adzuna call budget, response cache and persistent call counter.

The Adzuna key allows 25 calls in total, so these tests pin down that:
- a run never sends more than config.ADZUNA_MAX_CALLS_PER_RUN requests (retries included),
- a cached page is reused and costs nothing, on any later run,
- the all-time count survives between runs and enforces the 25-call quota,
- the graph stops fetching/broadening once the budget is spent and says so.

Every test writes to pytest's tmp_path, never to the real .cache folder.
"""

import os
from datetime import timedelta

import pytest

from scout import config
from scout.adzuna_usage import CallTracker, ResponseCache
from scout.graph import build_graph, route_after_fetch
from scout.llm import LLMAuthError
from scout.nodes import ScoutNodes
from scout.schemas import MarketBrief, ScoutRequest, SearchPlanDraft
from scout.tools import AdzunaClient, make_search_jobs_tool
from tests.fakes import NOW, FakeAdzunaSession, FakeResponse, bangalore_results, scripted_llm


class NoHttpSession:
    """A session that fails the test if any HTTP request is attempted."""

    def __init__(self):
        self.calls = []

    def get(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("an HTTP request was sent, but this run should be served from the cache")


def client(session, *, tracker=None, cache=None, sleeps=None, max_retries=3):
    return AdzunaClient(
        "id", "key", session=session, tracker=tracker, cache=cache, max_retries=max_retries,
        sleep=(sleeps.append if sleeps is not None else (lambda s: None)), now=lambda: NOW,
    )


def search(c, title="Data Analyst", where="Bangalore", max_results=100, max_days_old=30):
    return c.search(title=title, country="in", where=where, max_days_old=max_days_old, max_results=max_results)


def full_pages(n=150):
    """Enough results that every page is full, so each search wants 2 pages (2 calls)."""
    return FakeAdzunaSession(default=bangalore_results(n))


# ===========================================================================
# 1. The per-run cap
# ===========================================================================
def test_the_per_run_cap_is_a_config_constant_of_four():
    assert config.ADZUNA_MAX_CALLS_PER_RUN == 4
    assert config.ADZUNA_TOTAL_QUOTA == 25


def test_a_run_sends_at_most_the_capped_number_of_requests():
    session = full_pages()
    tracker = CallTracker(max_calls_per_run=4)
    c = client(session, tracker=tracker)

    first, second, third = search(c, "Data Analyst"), search(c, "Business Analyst"), search(c, "BI Analyst")

    assert len(session.calls) == 4                      # 2 pages + 2 pages, then nothing
    assert first["api_calls"] == 2 and second["api_calls"] == 2 and third["api_calls"] == 0
    assert len(second["postings"]) == 100 and second["calls_left"] == 0
    assert third["budget_exhausted"] and third["postings"] == []
    assert third["errors"] == []                        # a budget stop is not an API error
    assert "per-run limit of 4" in third["budget_note"]


def test_a_search_cut_short_by_the_budget_keeps_the_pages_it_got():
    session = full_pages()
    c = client(session, tracker=CallTracker(max_calls_per_run=3))
    search(c, "Data Analyst")                           # calls 1 and 2
    result = search(c, "Business Analyst")              # call 3 = page 1; page 2 refused

    assert len(session.calls) == 3
    assert len(result["postings"]) == 50 and result["budget_exhausted"]


def test_retries_count_against_the_cap_and_there_is_no_pointless_wait():
    session = FakeAdzunaSession(script=[FakeResponse(429)] * 10)
    sleeps: list[float] = []
    c = client(session, tracker=CallTracker(max_calls_per_run=2), sleeps=sleeps)

    result = search(c, max_results=50)

    assert len(session.calls) == 2                      # 1st try + 1 retry, then the cap
    assert len(sleeps) == 1                             # no wait before a retry that cannot be sent
    assert result["budget_exhausted"] and "rate limited" in result["budget_note"]


# ===========================================================================
# 2. The response cache
# ===========================================================================
def test_a_repeat_search_is_served_from_disk_with_no_http(tmp_path):
    cache = ResponseCache(tmp_path / "responses")
    first = search(client(full_pages(), tracker=CallTracker(max_calls_per_run=4), cache=cache))
    assert first["api_calls"] == 2 and first["cache_hits"] == 0
    assert len(list((tmp_path / "responses").glob("*.json"))) == 2   # one file per page

    no_http = NoHttpSession()
    tracker = CallTracker(max_calls_per_run=4)
    again = search(client(no_http, tracker=tracker, cache=cache))

    assert no_http.calls == [] and tracker.calls_this_run == 0
    assert again["api_calls"] == 0 and again["cache_hits"] == 2
    assert again["postings"] == first["postings"]       # same data, including the original fetched_at
    assert again["postings"][0]["fetched_at"] == NOW.isoformat(timespec="seconds")


def test_cache_keys_ignore_case_and_spacing_but_not_the_query():
    cache = ResponseCache("unused")
    base = dict(country="in", title="Data Analyst", where="Bangalore", max_days_old=30, page=1, page_size=50)
    same = dict(base, country=" IN ", title="data   analyst", where="BANGALORE ")
    assert cache.path_for(ResponseCache.make_key(**base)) == cache.path_for(ResponseCache.make_key(**same))

    for change in ({"where": "Mumbai"}, {"max_days_old": 60}, {"page": 2}, {"title": "Data Scientist"}, {"country": "gb"}):
        other = ResponseCache.make_key(**dict(base, **change))
        assert cache.path_for(other) != cache.path_for(ResponseCache.make_key(**base)), change


def test_failed_responses_are_not_cached(tmp_path):
    cache = ResponseCache(tmp_path)
    session = FakeAdzunaSession(script=[FakeResponse(500)])
    result = search(client(session, tracker=CallTracker(max_calls_per_run=4), cache=cache, max_retries=0), max_results=50)

    assert result["errors"] and not result["postings"]
    assert list(tmp_path.glob("*.json")) == []


def test_a_damaged_cache_file_is_ignored_and_rewritten(tmp_path):
    cache = ResponseCache(tmp_path)
    key = ResponseCache.make_key(country="in", title="Data Analyst", where="Bangalore", max_days_old=30, page=1, page_size=50)
    cache.path_for(key).write_text("{ not json", encoding="utf-8")
    assert cache.get(key) is None

    session = FakeAdzunaSession(default=bangalore_results(20))
    result = search(client(session, tracker=CallTracker(max_calls_per_run=4), cache=cache), max_results=50)
    assert result["api_calls"] == 1 and len(result["postings"]) == 20
    assert cache.get(key) is not None                  # replaced by the fresh response


def test_a_briefly_locked_cache_file_is_still_written(tmp_path, monkeypatch):
    """Windows: a virus scanner can hold the file open for a moment, which makes the
    rename fail. The write is retried, so the paid response is not lost."""
    real_replace = os.replace
    refused = []

    def replace_locked_once(src, dst):
        if not refused:
            refused.append(dst)
            raise PermissionError(13, "Access is denied")
        return real_replace(src, dst)

    monkeypatch.setattr("scout.adzuna_usage.os.replace", replace_locked_once)
    monkeypatch.setattr("scout.adzuna_usage.time.sleep", lambda seconds: None)
    cache = ResponseCache(tmp_path)
    key = ResponseCache.make_key(country="in", title="Data Analyst", where="Bangalore", max_days_old=30, page=1, page_size=50)
    cache.put(key, {"count": 0, "results": []}, NOW.isoformat())
    assert refused and cache.get(key) is not None


def test_cache_files_never_contain_the_api_keys(tmp_path):
    cache = ResponseCache(tmp_path)
    AdzunaClient("SECRET-ID", "SECRET-KEY", session=full_pages(), cache=cache, now=lambda: NOW).search(
        title="Data Analyst", country="in", where="Bangalore", max_days_old=30, max_results=50
    )
    text = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json"))
    assert text and "SECRET" not in text


# ===========================================================================
# 3. The persistent call counter
# ===========================================================================
def test_the_total_is_kept_across_runs(tmp_path):
    usage = tmp_path / "usage.json"
    run1 = CallTracker(max_calls_per_run=4, total_quota=25, usage_file=usage)
    search(client(full_pages(), tracker=run1))
    assert run1.total_calls == 2

    run2 = CallTracker(max_calls_per_run=4, total_quota=25, usage_file=usage)
    assert run2.total_calls == 2 and run2.quota_left == 23 and run2.calls_this_run == 0
    assert "2 of 25 used in total, 23 left" in run2.status_line()


def test_the_total_quota_stops_calls_even_below_the_run_cap(tmp_path):
    usage = tmp_path / "usage.json"
    usage.write_text('{"real_calls_total": 24}', encoding="utf-8")
    session = full_pages()
    tracker = CallTracker(max_calls_per_run=4, total_quota=25, usage_file=usage)
    assert tracker.calls_left() == 1

    result = search(client(session, tracker=tracker))

    assert len(session.calls) == 1 and len(result["postings"]) == 50
    assert result["budget_exhausted"] and "quota" in result["budget_note"]
    assert CallTracker(total_quota=25, usage_file=usage).quota_left == 0


def test_cache_only_mode_sends_nothing_but_still_reads_the_cache(tmp_path):
    cache = ResponseCache(tmp_path)
    search(client(full_pages(), cache=cache), title="Data Analyst")     # warm the cache

    no_http = NoHttpSession()
    c = client(no_http, tracker=CallTracker(max_calls_per_run=0), cache=cache)
    cached, uncached = search(c, title="Data Analyst"), search(c, title="Data Scientist")

    assert no_http.calls == []
    assert len(cached["postings"]) == 100 and cached["cache_hits"] == 2
    assert uncached["budget_exhausted"] and "cache-only" in uncached["budget_note"]


def test_every_real_call_prints_a_running_total(tmp_path):
    messages: list[str] = []
    tracker = CallTracker(max_calls_per_run=4, total_quota=25, usage_file=tmp_path / "usage.json", report=messages.append)
    cache = ResponseCache(tmp_path / "responses")
    search(client(full_pages(), tracker=tracker, cache=cache), max_results=50)
    search(client(full_pages(), tracker=tracker, cache=cache), max_results=50)   # same query: cached

    assert messages[0].startswith("[adzuna] API call 1/4 this run | 1 of 25 used in total, 24 left")
    assert messages[1].startswith("[adzuna] cache hit, no call used")
    assert tracker.summary() == (
        "Adzuna this run: 1 API call(s), 1 page(s) from cache. Total: 1 of 25 used in total, 24 left."
    )


def test_a_damaged_usage_file_counts_from_zero_instead_of_crashing(tmp_path):
    usage = tmp_path / "usage.json"
    usage.write_text("garbage", encoding="utf-8")
    assert CallTracker(total_quota=25, usage_file=usage).total_calls == 0


# ===========================================================================
# 4. The graph with a budget and a cache
# ===========================================================================
def build(session, *, tracker, cache=None, llm=None, now=NOW):
    llm = llm or scripted_llm()
    tool = make_search_jobs_tool(lambda: client(session, tracker=tracker, cache=cache))
    graph = build_graph(llm, tool, nodes=ScoutNodes(llm, tool, now=lambda: now))
    return graph, llm


def run(graph, thread_id="t", role="Data Analyst", location="Bangalore"):
    return graph.invoke({"request": ScoutRequest(role=role, location=location).model_dump()},
                        {"configurable": {"thread_id": thread_id}})


def test_spent_budget_routes_straight_to_analysis():
    assert route_after_fetch({"postings": [], "broaden_attempts": 0, "adzuna_budget_spent": True}) == "analyse"
    assert route_after_fetch({"postings": [], "broaden_attempts": 0, "adzuna_budget_spent": False}) == "broaden"


def test_graph_stops_after_four_calls_and_says_so_in_the_run_notes():
    plan = SearchPlanDraft(title_variants=["Data Analyst", "Business Data Analyst", "Reporting Analyst"], country="in",
                           where="Bangalore", max_days_old=30, target_count=300, rationale="Three titles.")
    session = FakeAdzunaSession({
        "data analyst": bangalore_results(100, start=0),
        "business data analyst": bangalore_results(100, start=100),
        "reporting analyst": bangalore_results(100, start=200),
    })
    graph, _ = build(session, tracker=CallTracker(max_calls_per_run=config.ADZUNA_MAX_CALLS_PER_RUN),
                     llm=scripted_llm({SearchPlanDraft: plan}))
    result = run(graph)

    assert len(session.calls) == 4                      # 2 pages x 2 titles; the 3rd title never sent
    notes = MarketBrief.model_validate(result["brief"]).run_notes
    assert notes.adzuna_api_calls == 4 and notes.postings_analysed == 200
    assert [q.api_calls for q in notes.queries] == [2, 2, 0]
    assert notes.queries[2].error == "not run: call budget spent"
    assert any(w.startswith("Adzuna call budget reached") for w in notes.warnings)
    assert "| API calls | Cached pages |" in result["brief_markdown"]


def test_too_few_postings_with_a_spent_budget_stops_broadening():
    session = FakeAdzunaSession(default=bangalore_results(5))     # every search returns the same 5
    graph, llm = build(session, tracker=CallTracker(max_calls_per_run=config.ADZUNA_MAX_CALLS_PER_RUN))
    result = run(graph)

    # fetch: 2 calls -> 5 postings -> broaden once -> fetch: 2 more calls, 3rd search refused -> analyse
    assert len(session.calls) == 4
    assert result["broaden_attempts"] == 1 and llm.count("BroadenSuggestion") == 1
    warnings = MarketBrief.model_validate(result["brief"]).run_notes.warnings
    assert any(w.startswith("Not broadening the search") for w in warnings)
    assert any("Only 5 unique postings" in w for w in warnings)


def test_a_repeat_run_from_the_cache_makes_no_calls_and_gives_the_same_figures(tmp_path):
    cache = ResponseCache(tmp_path / "responses")
    results = bangalore_results(60)
    live = FakeAdzunaSession({"data analyst": results[:40], "business data analyst": results[30:]})
    first = run(build(live, tracker=CallTracker(max_calls_per_run=4), cache=cache)[0])
    assert len(live.calls) == 2

    # Ten days later, cache-only: nothing is sent and recency is still measured from the fetch.
    no_http = NoHttpSession()
    later = NOW + timedelta(days=10)
    second = run(build(no_http, tracker=CallTracker(max_calls_per_run=0), cache=cache, now=later)[0])

    assert no_http.calls == []
    assert second["metrics"] == first["metrics"]
    notes = MarketBrief.model_validate(second["brief"]).run_notes
    assert notes.adzuna_api_calls == 0 and notes.adzuna_cache_hits == 2
    assert any("came from the local cache (fetched 2026-12-13)" in a for a in notes.assumptions)


@pytest.mark.parametrize("cap", [0, 1])
def test_tiny_budgets_still_produce_a_brief(cap):
    session = FakeAdzunaSession(default=bangalore_results(40))
    graph, _ = build(session, tracker=CallTracker(max_calls_per_run=cap))
    result = run(graph)

    assert len(session.calls) == cap
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.postings_analysed == (40 if cap else 0)
    assert any("budget" in w for w in brief.run_notes.warnings)


def test_a_rejected_llm_key_or_model_stops_the_run_before_any_adzuna_call():
    def rejected(user):
        raise LLMAuthError("The LLM provider did not accept the model or endpoint")

    from scout.schemas import AmbiguityCheck

    session = FakeAdzunaSession(default=bangalore_results(40))
    graph, _ = build(session, tracker=CallTracker(max_calls_per_run=4), llm=scripted_llm({AmbiguityCheck: rejected}))
    with pytest.raises(LLMAuthError):
        run(graph)
    assert session.calls == []


def test_a_plan_with_too_many_titles_is_trimmed_so_no_search_is_skipped():
    plan = SearchPlanDraft(title_variants=["Data Analyst", "Business Data Analyst", "Data Analytics Analyst",
                                           "Reporting Analyst", "BI Analyst"], country="in", where="Bangalore",
                           max_days_old=30, target_count=150, rationale="Five titles, as in the live run.")
    session = FakeAdzunaSession(default=bangalore_results(40))     # short pages: one call per title
    graph, _ = build(session, tracker=CallTracker(max_calls_per_run=config.ADZUNA_MAX_CALLS_PER_RUN),
                     llm=scripted_llm({SearchPlanDraft: plan}))
    result = run(graph)

    notes = MarketBrief.model_validate(result["brief"]).run_notes
    assert [q.title for q in notes.queries] == ["Data Analyst", "Business Data Analyst", "Data Analytics Analyst", "Reporting Analyst"]
    assert len(session.calls) == 4 and all(q.error is None for q in notes.queries)
    assert any("dropped 'BI Analyst'" in a for a in notes.assumptions)
    assert not any(w.startswith("Adzuna call budget reached") for w in notes.warnings)
