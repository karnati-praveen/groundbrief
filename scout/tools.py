"""Adzuna Jobs API client and the `search_jobs` LangChain tool.

Two layers:
- AdzunaClient: plain HTTP with retries. Handles rate limits (HTTP 429 with
  Retry-After), server errors (5xx), timeouts and connection errors using
  exponential backoff. Auth errors (401/403) are "fatal": retrying cannot help.
  Every page goes through the disk cache first and the call budget second
  (adzuna_usage.py), so a cached page is free and no request is ever sent
  once the budget is spent.
- make_search_jobs_tool(): wraps the client as a LangChain @tool. The tool is
  bound to the LLM (`bind_tools`) so the model decides which queries to run;
  our code executes them. The tool NEVER raises: failures come back as data
  (`errors`, `fatal`) so one bad call cannot crash the graph.

API keys are sent as query parameters (Adzuna's design), so every error
message passes through `redact()` before it is logged or stored.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from . import config
from . import reference as ref
from .adzuna_usage import CallTracker, ResponseCache
from .analysis import clean_text
from .state import Posting

logger = logging.getLogger(__name__)

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"


class AdzunaError(Exception):
    """A failed Adzuna request.

    fatal=True: retrying cannot succeed (bad credentials).
    budget_exhausted=True: the request was NOT sent because the call budget is spent.
    """

    def __init__(self, message: str, *, fatal: bool = False, budget_exhausted: bool = False):
        super().__init__(message)
        self.fatal = fatal
        self.budget_exhausted = budget_exhausted


_SECRET_PARAM_RE = re.compile(r"(app_id|app_key)=[^&\s'\"]+", re.I)


def redact(text: str) -> str:
    """Hide app_id/app_key values that requests puts in URLs inside error messages."""
    return _SECRET_PARAM_RE.sub(r"\1=***", text)


_TRACKING_PARAMS = {"app_id", "app_key"}


def clean_job_url(url: str) -> str:
    """Drop tracking parameters from an Adzuna job link.

    Adzuna's redirect links end in `?utm_medium=api&utm_source=<your app id>`.
    The link works without them, and removing them means postings.json (and the
    web app's postings table) never carries the account's app id, so run outputs
    can be committed. Other query parameters are kept.
    """
    parts = urlsplit(url or "")
    kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS]
    return urlunsplit(parts._replace(query=urlencode(kept)))


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def parse_posting(raw: dict[str, Any], country: str, source_query: str, fetched_at: str | None = None) -> Posting | None:
    """Normalise one Adzuna result into our Posting shape. None if it has no id.

    `fetched_at` is when Adzuna returned the page (for a cached page, the time it
    was originally fetched). Recency is measured from it, so cached data gives
    the same "posted in the last 7 days" figures on any later day.
    """
    posting_id = str(raw.get("id") or "").strip()
    if not posting_id:
        return None
    return Posting(
        id=posting_id,
        title=clean_text(raw.get("title")),
        company=clean_text((raw.get("company") or {}).get("display_name")) or "Unknown",
        location=clean_text((raw.get("location") or {}).get("display_name")),
        created=raw.get("created"),
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        # Adzuna marks salaries it estimated itself with salary_is_predicted = "1"
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")).strip() == "1",
        currency=ref.local_currency(country),
        contract_time=raw.get("contract_time"),
        description=clean_text(raw.get("description")),
        url=clean_job_url(str(raw.get("redirect_url") or "")),
        source_query=source_query,
        fetched_at=fetched_at,
    )


class AdzunaClient:
    """Minimal Adzuna search client with retries, backoff, a disk cache and a call budget.

    `session`, `sleep` and `now` are injectable so tests can fake HTTP, skip
    waiting and fix the clock. Without `cache` nothing is cached; without
    `tracker` calls are counted but not limited.
    """

    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        session: requests.Session | None = None,
        timeout: float = 15.0,
        max_retries: int = 3,
        backoff_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        cache: ResponseCache | None = None,
        tracker: CallTracker | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        if not app_id or not app_key:
            raise AdzunaError(
                "Adzuna credentials are missing: set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env", fatal=True
            )
        self._app_id = app_id
        self._app_key = app_key
        self._session = session or requests.Session()
        self._timeout = timeout
        self._max_retries = max_retries
        self._backoff = backoff_seconds
        self._sleep = sleep
        self._cache = cache
        self.tracker = tracker or CallTracker()
        self._now = now

    def _wait_seconds(self, attempt: int, response: requests.Response | None) -> float:
        """Honour Retry-After when the API sends it, else exponential backoff (2s, 4s, 8s)."""
        if response is not None:
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.strip().isdigit():
                return min(float(retry_after), 60.0)
        return self._backoff * (2**attempt)

    def _get_page(self, country: str, page: int, params: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """One result page as (Adzuna JSON, fetched_at ISO time).

        Order of checks: 1) cache -> free; 2) budget -> refuse without sending;
        3) send, counting the request before it goes out (retries count too).
        """
        key = ResponseCache.make_key(
            country=country, title=params["title_only"], where=params.get("where", ""),
            max_days_old=params["max_days_old"], page=page, page_size=params["results_per_page"],
        )
        label = f"{country} | '{params['title_only']}' | {params.get('where') or 'whole country'} | {params['max_days_old']}d | page {page}"
        if self._cache is not None:
            entry = self._cache.get(key)
            if entry is not None:
                self.tracker.record_cache_hit(label)
                return entry["response"], entry["fetched_at"]

        url = ADZUNA_URL.format(country=country, page=page)
        query = {"app_id": self._app_id, "app_key": self._app_key, **params}
        last_problem = ""
        for attempt in range(self._max_retries + 1):
            if not self.tracker.can_call():
                detail = f" (last problem: {last_problem})" if last_problem else ""
                raise AdzunaError(self.tracker.refusal_reason() + detail, budget_exhausted=True)
            self.tracker.record_call(label)
            response = None
            try:
                response = self._session.get(
                    url, params=query, timeout=self._timeout, headers={"Accept": "application/json"}
                )
            except requests.Timeout:
                last_problem = f"timed out after {self._timeout:.0f}s"
            except requests.RequestException as exc:  # DNS, connection reset, ...
                last_problem = f"network error: {redact(str(exc))[:200]}"
            else:
                status = response.status_code
                if status == 200:
                    try:
                        data = response.json()
                    except ValueError as exc:
                        raise AdzunaError("Adzuna returned a response that is not valid JSON") from exc
                    fetched_at = self._now().isoformat(timespec="seconds")
                    if self._cache is not None:
                        self._cache.put(key, data, fetched_at)  # only successful responses are cached
                    return data, fetched_at
                if status in (401, 403):
                    raise AdzunaError(
                        f"Adzuna rejected the credentials (HTTP {status}); check ADZUNA_APP_ID and ADZUNA_APP_KEY",
                        fatal=True,
                    )
                if status == 429 or status >= 500:
                    last_problem = "rate limited (HTTP 429)" if status == 429 else f"server error (HTTP {status})"
                else:  # other 4xx: a bad request will not get better by retrying
                    raise AdzunaError(f"Adzuna request failed (HTTP {status}): {redact(response.text)[:200]}")

            # Only wait if another attempt is both allowed by the retry limit and
            # affordable; otherwise the loop top refuses straight away (no pointless sleep).
            if attempt < self._max_retries and self.tracker.can_call():
                wait = self._wait_seconds(attempt, response)
                logger.warning("Adzuna %s; retrying in %.0fs (attempt %d/%d)", last_problem, wait, attempt + 1, self._max_retries)
                self._sleep(wait)
        raise AdzunaError(f"Adzuna request gave up after {self._max_retries + 1} attempts: {last_problem}")

    def search(self, *, title: str, country: str, where: str, max_days_old: int, max_results: int) -> dict[str, Any]:
        """Fetch at least `max_results` postings (if Adzuna has them), paging 50 at a time, newest first.

        `max_results` only decides how many pages to request. Every posting on a
        page that was fetched is kept: the call is already spent (or the page is
        cached), so trimming would throw paid-for data away.

        Returns a dict (never raises) with: postings, total_available, errors,
        fatal, api_calls / cache_hits (for this search), budget_exhausted and
        budget_note (a page was skipped because the call budget is spent), and
        calls_left (budget left for the run, None = unlimited).
        Postings fetched before an error or a budget stop are kept.
        """
        country = country.lower()
        postings: list[Posting] = []
        errors: list[str] = []
        fatal = False
        budget_note: str | None = None
        total_available = None
        calls_before = self.tracker.calls_this_run
        hits_before = self.tracker.cache_hits_this_run
        # Always request full pages of 50. Adzuna computes page N's offset as
        # (N-1) * results_per_page, so the size must not change between pages, and
        # a fixed size means one cached page serves any request for up to 50 results.
        per_page = config.ADZUNA_PAGE_SIZE
        pages = math.ceil(max_results / per_page)
        for page in range(1, pages + 1):
            params: dict[str, Any] = {
                "results_per_page": per_page,
                "title_only": title,        # match the title, not any word in the ad
                "max_days_old": max_days_old,
                "sort_by": "date",
            }
            if where:
                params["where"] = where
            try:
                data, fetched_at = self._get_page(country, page, params)
            except AdzunaError as exc:
                if exc.budget_exhausted:
                    budget_note = str(exc)
                else:
                    errors.append(str(exc))
                    fatal = exc.fatal
                break
            total_available = data.get("count", total_available)
            results = data.get("results") or []
            for raw in results:
                posting = parse_posting(raw, country, title, fetched_at)
                if posting:
                    postings.append(posting)
            if len(results) < per_page or len(postings) >= max_results:  # last page, or enough
                break
        return {
            "query": {"title": title, "country": country, "where": where, "max_days_old": max_days_old},
            "postings": postings,
            "total_available": total_available,
            "errors": errors,
            "fatal": fatal,
            "api_calls": self.tracker.calls_this_run - calls_before,
            "cache_hits": self.tracker.cache_hits_this_run - hits_before,
            "budget_exhausted": budget_note is not None,
            "budget_note": budget_note,
            "calls_left": self.tracker.calls_left(),
        }


class SearchJobsInput(BaseModel):
    """Arguments the LLM fills in when it calls the tool (also validated by Pydantic)."""

    title: str = Field(description="Job title to search for in posting titles, e.g. 'Data Analyst'.")
    country: str = Field(description="Adzuna country code, e.g. 'in', 'us', 'gb'.")
    where: str = Field(default="", description="City/region/state, e.g. 'Bangalore'. Empty = whole country.")
    max_days_old: int = Field(default=30, description="Only postings from the last N days.")
    max_results: int = Field(
        default=50, description="Postings wanted (10-100). Pages hold 50, and every posting on a fetched page is returned."
    )


def _failed_search(query: dict[str, Any], error: str, *, fatal: bool = False) -> dict[str, Any]:
    """Result for a search that could not run, in the same shape as AdzunaClient.search()."""
    return {"query": query, "postings": [], "total_available": None, "errors": [error], "fatal": fatal,
            "api_calls": 0, "cache_hits": 0, "budget_exhausted": False, "budget_note": None, "calls_left": None}


def make_search_jobs_tool(client_factory: Callable[[], AdzunaClient]) -> BaseTool:
    """Build the `search_jobs` tool around a client factory (injected for tests).

    The factory is called lazily, so missing credentials surface as a clear
    tool error instead of an import-time crash. The CLI's factory hands every
    call the same cache and call tracker, so the budget covers the whole run.
    """

    @tool("search_jobs", args_schema=SearchJobsInput)
    def search_jobs(title: str, country: str, where: str = "", max_days_old: int = 30, max_results: int = 50) -> dict:
        """Search live job postings on Adzuna by job title and location. Returns normalised postings."""
        country = country.lower().strip()
        query = {"title": title, "country": country, "where": where, "max_days_old": max_days_old}
        if country not in ref.ADZUNA_COUNTRIES:
            return _failed_search(query, f"Unsupported Adzuna country code '{country}'")
        try:
            client = client_factory()
            return client.search(
                title=title,
                country=country,
                where=where,
                max_days_old=max(1, min(int(max_days_old), config.MAX_DAYS_OLD_CAP)),
                max_results=max(10, min(int(max_results), 100)),
            )
        except AdzunaError as exc:
            return _failed_search(query, str(exc), fatal=exc.fatal)
        except Exception as exc:  # last line of defence: the tool must never crash the graph
            logger.error("search_jobs failed unexpectedly: %s", redact(str(exc))[:200])
            return _failed_search(query, f"Unexpected error: {redact(str(exc))[:200]}")

    return search_jobs
