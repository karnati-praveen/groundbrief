"""Typed state schema for the LangGraph StateGraph.

Design choice: the graph state is a TypedDict of plain JSON-friendly values
(str, int, list, dict). That keeps it cheap to copy and lets any checkpointer
(MemorySaver now, SQLite/Postgres later) serialise it without custom types.
Pydantic models (schemas.py) are used at the *boundaries* where data must be
validated: user input, LLM output, and the final brief.

Each node returns a partial dict; LangGraph merges it into the state. Fields
annotated with `operator.add` are *appended to* instead of overwritten, so
several nodes can each add notes and warnings.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

WorkMode = Literal["remote", "onsite", "hybrid", "any"]
PayPeriod = Literal["annual", "monthly", "hourly"]


class Request(TypedDict):
    """What the user asked for (validated by schemas.ScoutRequest at intake)."""

    role: str
    location: str
    seniority: str | None
    work_mode: WorkMode
    currency: str | None      # None -> the user's saved default, else the local currency of the country searched
    period: PayPeriod         # pay period used in the brief (intake fills it: given > saved default > annual)


class Ambiguity(TypedDict):
    is_ambiguous: bool
    reasons: list[str]
    questions: list[str]      # 1-3 clarifying questions when ambiguous


class QA(TypedDict):
    question: str
    answer: str


class Plan(TypedDict):
    """Search plan. Produced by the LLM, then validated and clamped in Python."""

    title_variants: list[str]  # job titles to search, user's role first
    country: str               # Adzuna country code, e.g. "in", "us"
    where: str                 # Adzuna location text; "" = whole country
    max_days_old: int          # date range: postings from the last N days
    target_count: int          # how many unique postings to aim for
    currency: str              # reporting currency (resolved from request + country)
    rationale: str


class QueryLog(TypedDict):
    """One call to the search_jobs tool, kept for the run notes."""

    title: str
    where: str
    country: str
    max_days_old: int
    returned: int
    total_available: int | None  # Adzuna's count of ALL matching postings (we fetch only the newest page or two)
    error: str | None
    api_calls: int             # real Adzuna HTTP requests this search made (retries included)
    cache_hits: int            # result pages served from the disk cache instead


class Posting(TypedDict):
    """One job posting, normalised from Adzuna's response (see tools.parse_posting)."""

    id: str
    title: str
    company: str
    location: str
    created: str | None        # ISO-8601 timestamp
    salary_min: float | None
    salary_max: float | None
    salary_is_predicted: bool  # True = Adzuna's estimate, not disclosed by the employer
    currency: str              # local currency of the Adzuna country
    contract_time: str | None  # full_time / part_time
    description: str           # Adzuna returns a snippet (~500 characters), not the full ad
    url: str
    source_query: str          # which title variant found it
    fetched_at: str | None     # when Adzuna returned it (original time for cached pages)


class SkillTask(TypedDict):
    """Input of one parallel extract_skills branch, sent with Send() (not a state field)."""

    chunk_index: int
    chunk_postings: list[Posting]   # at most config.LLM_EXTRACTION_CHUNK postings


class SkillChunkResult(TypedDict):
    """Output of one extract_skills branch; analyse merges all of them."""

    chunk_index: int
    skills: dict[str, list[str]]    # posting id -> skills found in that posting (grounded, canonical names)
    sources: dict[str, str]         # posting id -> "llm" or "lexicon" (fallback when the model failed)
    ungrounded_dropped: int         # model-extracted skills not found in the posting text


class ScoutState(TypedDict, total=False):
    # --- intake -------------------------------------------------------------
    request: Request
    remember_preferences: bool        # set by the caller: save this request's currency/period as the user's defaults
    ambiguity: Ambiguity
    clarifications: list[QA]          # questions asked + answers given at the pause
    # --- planning and fetching ---------------------------------------------
    plan: Plan
    review_plan: bool                 # set by the caller: pause after planning so the user approves or edits the plan
    plan_review: str                  # what the user decided at that pause (run notes)
    queries_run: Annotated[list[QueryLog], operator.add]
    postings: list[Posting]           # unique postings so far (overwritten each fetch)
    duplicates_removed: int
    broaden_attempts: int
    fatal_error: str | None           # e.g. Adzuna rejected the keys: stop fetching
    adzuna_budget_spent: bool         # call budget used up: no more fetching or broadening
    adzuna_api_calls: int             # real Adzuna requests this run
    adzuna_cache_hits: int            # result pages served from the cache this run
    # --- analysis and output -----------------------------------------------
    skill_results: Annotated[list[SkillChunkResult], operator.add]  # one per parallel extract_skills branch
    metrics: dict[str, Any]           # schemas.MarketMetrics as JSON
    brief: dict[str, Any]             # schemas.MarketBrief as JSON
    brief_markdown: str
    # --- run notes (appended by any node) -----------------------------------
    notes: Annotated[list[str], operator.add]     # assumptions and decisions
    warnings: Annotated[list[str], operator.add]  # things that went wrong but were handled
