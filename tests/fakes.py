"""Test doubles: a scripted LLM, a fake Adzuna HTTP session and mock posting data.

Nothing here touches the network or needs API keys.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import requests
from pydantic import BaseModel

from scout.llm import LLMError
from scout.schemas import (
    AmbiguityCheck,
    BriefJudgement,
    BroadenSuggestion,
    ClaimCheck,
    InsightImplication,
    PostingSkills,
    RefinedRequest,
    SearchPlanDraft,
    SkillExtraction,
)

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Fake LLM
# ---------------------------------------------------------------------------
class FakeLLM:
    """Implements scout.llm.LLMClient with scripted answers per output schema.

    `responses[schema]` is either a model instance, an exception, or a function
    of the user prompt returning one of those. Missing schema -> LLMError,
    which exercises the nodes' fallback paths. Validators run like the real client.
    """

    model_name = "fake-llm"

    def __init__(self, responses: dict[type, Any] | None = None, tool_calls_fn: Callable[[str], list] | None = None):
        self.responses = responses or {}
        self.tool_calls_fn = tool_calls_fn
        self.calls: list[tuple[str, str]] = []

    def structured(self, schema, *, system, user, validate=None):
        self.calls.append((schema.__name__, user))
        handler = self.responses.get(schema)
        if handler is None:
            raise LLMError(f"no scripted response for {schema.__name__}")
        result = handler(user) if callable(handler) and not isinstance(handler, BaseModel) else handler
        if isinstance(result, Exception):
            raise result
        problems = validate(result) if validate else []
        if problems:
            raise LLMError("; ".join(problems))
        return result

    def tool_calls(self, tools, *, system, user):
        self.calls.append(("tool_calls", user))
        if self.tool_calls_fn is None:
            raise LLMError("no scripted tool calls")
        return self.tool_calls_fn(user)

    def count(self, schema_name: str) -> int:
        return sum(1 for name, _ in self.calls if name == schema_name)


# Scripted behaviour used by the end-to-end graph tests ---------------------
def _ambiguity(user: str) -> AmbiguityCheck:
    if '"role": "Engineer"' in user:
        return AmbiguityCheck(
            is_ambiguous=True,
            reasons=["'Engineer' covers many disciplines."],
            questions=[
                "Which engineering discipline (e.g. software, mechanical, electrical, civil)?",
                "All of Texas, or a specific city (e.g. Austin, Houston, Dallas)?",
                "What seniority level?",
            ],
        )
    return AmbiguityCheck(is_ambiguous=False)


def _refine(user: str) -> RefinedRequest:
    return RefinedRequest(role="Software Engineer", location="Texas", seniority="mid", summary="Software, all of Texas.")


def _plan(user: str) -> SearchPlanDraft:
    if "Software Engineer" in user:
        return SearchPlanDraft(title_variants=["Software Engineer", "Software Developer"], country="us",
                               where="Texas", max_days_old=30, target_count=150, rationale="US software roles.")
    return SearchPlanDraft(title_variants=["Data Analyst", "Business Data Analyst"], country="in",
                           where="Bangalore", max_days_old=30, target_count=150, rationale="Common analyst titles.")


_BLOCK_RE = re.compile(r"posting_id: (?P<id>.+)\ntitle: (?P<title>.*)\ntext: (?P<text>.*)")
_KNOWN = ["SQL", "Postgres", "PostgreSQL", "Excel", "Power BI", "Python", "Tableau", "Java", "AWS"]


def _skills(user: str) -> SkillExtraction:
    """Extract by keyword, keeping the text's spelling, plus one invented skill
    ("Kubernetes") per posting so the grounding check has something to drop."""
    items = []
    for match in _BLOCK_RE.finditer(user):
        text = f"{match['title']} {match['text']}"
        found = [k for k in _KNOWN if re.search(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", text)]
        items.append(PostingSkills(posting_id=match["id"].strip(), skills=found + ["Kubernetes"]))
    return SkillExtraction(items=items)


def _judgement(user: str) -> BriefJudgement:
    candidates = user.split("TITLE CANDIDATES:\n", 1)[1].splitlines()
    first = re.sub(r"\s*\(.*\)$", "", candidates[0][2:])
    return BriefJudgement(
        summary="Demand is steady and employers compete on pay and speed.",
        recommended_title=first,
        title_rationale="It is the title most employers use.",
        implications=[InsightImplication(insight_id="demand_volume", implication="There is a healthy candidate market.")],
        outlook_label="Competitive",
        outlook_reason="Many employers are hiring for similar skills.",
    )


def _tool_calls(user: str) -> list[dict]:
    """Behaves like a well-behaved model: one call per planned title, suggested size."""
    plan = json.loads(user.split("Plan:\n", 1)[1].split("\n\nAlready searched", 1)[0])
    per_call = int(re.search(r"Suggested max_results per call: (\d+)", user).group(1))
    return [{"name": "search_jobs", "args": {"title": t, "country": plan["country"], "where": plan["where"],
                                             "max_days_old": plan["max_days_old"], "max_results": per_call}}
            for t in plan["title_variants"]]


def scripted_llm(overrides: dict[type, Any] | None = None) -> FakeLLM:
    """FakeLLM with sensible scripted answers; `overrides` replaces answers per schema."""
    responses: dict[type, Any] = {
        AmbiguityCheck: _ambiguity,
        RefinedRequest: _refine,
        SearchPlanDraft: _plan,
        SkillExtraction: _skills,
        BriefJudgement: _judgement,
        ClaimCheck: ClaimCheck(),            # the second-pass checker finds nothing unsupported
        BroadenSuggestion: BroadenSuggestion(extra_title_variants=["Reporting Analyst"], rationale="Adjacent title."),
    }
    responses.update(overrides or {})
    return FakeLLM(responses, tool_calls_fn=_tool_calls)


# ---------------------------------------------------------------------------
# Fake Adzuna HTTP layer
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None, headers: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeAdzunaSession:
    """Stands in for requests.Session.

    - `results_by_title`: title (lower-case) -> list of raw Adzuna results; pages
      are sliced like the real API ((page-1) * results_per_page).
    - `script`: optional list of FakeResponse/exceptions returned first, in order.
    """

    def __init__(self, results_by_title: dict[str, list[dict]] | None = None, script: list | None = None, default: list[dict] | None = None):
        self.results_by_title = {k.lower(): v for k, v in (results_by_title or {}).items()}
        self.default = default or []
        self.script = list(script or [])
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, dict(params or {})))
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        page = int(url.rstrip("/").rsplit("/", 1)[1])
        per_page = int(params["results_per_page"])
        results = self.results_by_title.get(str(params.get("title_only", "")).lower(), self.default)
        return FakeResponse(200, {"count": len(results), "results": results[(page - 1) * per_page : page * per_page]})


def timeout_error() -> requests.Timeout:
    return requests.Timeout("read timed out")


# ---------------------------------------------------------------------------
# Mock postings
# ---------------------------------------------------------------------------
def adzuna_result(
    i: int,
    *,
    title: str = "Data Analyst",
    company: str = "Acme Analytics Pvt Ltd",
    location: str = "Bangalore, Karnataka",
    days_ago: float = 1,
    salary_min: float | None = None,
    salary_max: float | None = None,
    predicted: bool = False,
    description: str = "Analyse data with SQL and Excel.",
) -> dict:
    """One raw result shaped like Adzuna's JSON."""
    return {
        "id": str(100000 + i),
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "created": (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": "1" if predicted else "0",
        "description": description,
        "redirect_url": f"https://example.test/job/{i}",
        "contract_time": "full_time",
    }


BIG_EMPLOYERS = ["Acme Analytics Pvt Ltd", "Globex India", "Initech", "Umbrella Data", "Stark Insights"]
TITLES = [
    "Data Analyst", "Senior Data Analyst", "Junior Data Analyst", "Data Analyst II", "Business Data Analyst",
    "Lead Data Analyst", "Data Analyst - Marketing", "Data Analyst (Finance)", "Product Data Analyst",
    "Data Reporting Analyst", "Associate Data Analyst", "Data Analyst Intern",
]
CITIES = ["Bangalore, Karnataka", "Whitefield, Bangalore", "Koramangala, Bangalore"]
DESCRIPTIONS = [
    "Strong SQL and Advanced Excel. Build Power BI dashboards. Hybrid working.",
    "Python and SQL on Postgres. Tableau reporting.",
    "Excel, SQL and PostgreSQL experience required. Remote friendly.",
    "Power BI, SQL, stakeholder reporting.",
]


def bangalore_results(n: int = 60, start: int = 0) -> list[dict]:
    """Varied, unique data-analyst postings.

    Even i: one of 5 big employers; odd i: a one-off employer. Titles and cities
    are chosen so title+company+location never repeats (up to 360 postings).
    Every 3rd posting discloses annual INR pay, some others carry Adzuna-predicted
    pay, and descriptions use skill variants (Postgres / PostgreSQL).
    """
    results = []
    for k in range(n):
        i = start + k
        salary: dict[str, Any] = {}
        if i % 3 == 0:
            base = 600_000 + (i % 10) * 100_000
            salary = {"salary_min": base, "salary_max": base + 200_000}
        elif i % 7 == 0:
            salary = {"salary_min": 900_000, "salary_max": 1_100_000, "predicted": True}
        results.append(
            adzuna_result(
                i,
                title=TITLES[(i // 2) % len(TITLES)],
                company=BIG_EMPLOYERS[i % 5] if i % 2 == 0 else f"Startup {i}",
                location=CITIES[(i // 120) % len(CITIES)],
                days_ago=(i % 20) + 0.5,
                description=DESCRIPTIONS[i % len(DESCRIPTIONS)],
                **salary,
            )
        )
    return results
