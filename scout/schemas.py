"""Pydantic models: validated input, LLM outputs, computed metrics and the final brief.

Three groups:
1. ScoutRequest      - validates what the user typed (CLI -> graph).
2. LLM output models - the model must return exactly these shapes. They are
                       requested through LangChain's `with_structured_output`
                       and re-validated by Pydantic; malformed output is retried.
3. Metrics + brief   - MarketMetrics holds every number (computed in Python);
                       MarketBrief is the final deliverable, saved as JSON and
                       rendered to Markdown.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .config import MAX_TITLE_VARIANTS

Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


# ===========================================================================
# 1. User input
# ===========================================================================
class ScoutRequest(BaseModel):
    role: str = Field(min_length=2, max_length=80)
    location: str = Field(min_length=2, max_length=80)
    seniority: str | None = None
    work_mode: Literal["remote", "onsite", "hybrid", "any"] = "any"
    currency: str | None = Field(default=None, description="ISO 4217 code, e.g. INR, USD")
    # None = not given: intake uses the user's saved default (memory.py), else "annual".
    period: Literal["annual", "monthly", "hourly"] | None = None

    @field_validator("role", "location", mode="before")
    @classmethod
    def _strip(cls, value: str) -> str:
        return " ".join(str(value).split())

    @field_validator("seniority", mode="before")
    @classmethod
    def _blank_to_none(cls, value: str | None) -> str | None:
        value = " ".join(str(value).split()) if value is not None else ""
        return value or None

    @field_validator("currency", mode="before")
    @classmethod
    def _currency_code(cls, value: str | None) -> str | None:
        if value is None or not str(value).strip():
            return None
        code = str(value).strip().upper()
        if len(code) != 3 or not code.isalpha():
            raise ValueError("currency must be a 3-letter ISO code such as INR or USD")
        return code


# ===========================================================================
# 2. LLM outputs (judgement and extraction only - never arithmetic)
# ===========================================================================
class AmbiguityCheck(BaseModel):
    is_ambiguous: bool = Field(description="True only if a sensible search cannot be planned without asking.")
    reasons: list[str] = Field(default_factory=list, description="Why the request is ambiguous (empty if not).")
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short clarifying questions, most important first. Empty if not ambiguous.",
    )


class RefinedRequest(BaseModel):
    role: str = Field(description="Specific job title to research, e.g. 'Software Engineer'.")
    location: str = Field(description="Location to search, e.g. 'Austin, Texas' or 'Texas'.")
    seniority: str | None = Field(default=None, description="Seniority if the user gave one, else null.")
    summary: str = Field(description="One sentence describing what the answers changed.")


class SearchPlanDraft(BaseModel):
    title_variants: list[str] = Field(description=f"2-{MAX_TITLE_VARIANTS} job titles to search; the user's role first.")
    country: str = Field(description="Adzuna country code, e.g. 'in' for India, 'us' for the United States.")
    where: str = Field(description="Location text for Adzuna, e.g. 'Bangalore'. Empty string = whole country.")
    max_days_old: int = Field(description="Only postings from the last N days. Normally 30.")
    target_count: int = Field(description="How many unique postings to aim for (50-300). Normally 150.")
    rationale: str = Field(description="One sentence explaining the plan.")


class BroadenSuggestion(BaseModel):
    extra_title_variants: list[str] = Field(
        default_factory=list, description="Up to 3 close substitute titles not searched yet."
    )
    rationale: str = Field(default="", description="One sentence.")


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list, description="Skills written in this posting's text.")


class SkillExtraction(BaseModel):
    items: list[PostingSkills]


class InsightImplication(BaseModel):
    insight_id: str
    implication: str = Field(description="One sentence: what this fact means for hiring.")


class BriefJudgement(BaseModel):
    """The only part of the brief written by the LLM. Numbers come from FACTS."""

    summary: str = Field(description="2-3 sentences for a hiring manager.")
    recommended_title: str = Field(description="Exactly one of the TITLE CANDIDATES.")
    title_rationale: str = Field(description="One sentence.")
    implications: list[InsightImplication] = Field(default_factory=list)
    outlook_label: OutlookLabel
    outlook_reason: str = Field(description="One line explaining the outlook label.")


class UnsupportedClaim(BaseModel):
    text: str = Field(description="The phrase from the draft, quoted exactly.")
    reason: str = Field(description="One line: why FACTS do not support it.")


class ClaimCheck(BaseModel):
    """A second model pass: which claims in a draft judgement FACTS do not support."""

    unsupported: list[UnsupportedClaim] = Field(default_factory=list, description="Empty when every claim is supported.")


# ===========================================================================
# 3a. Metrics - computed in plain Python by analysis.py
# ===========================================================================
class EmployerCount(BaseModel):
    name: str
    postings: int


class TitleCount(BaseModel):
    title: str
    postings: int


class SkillStat(BaseModel):
    name: str
    postings: int            # number of postings that mention the skill (once per posting)
    share: float             # postings / total postings analysed (0-1)


class DemandMetrics(BaseModel):
    total_postings: int
    within_7_days: int
    within_14_days: int
    within_30_days: int
    undated: int
    median_age_days: float | None
    distinct_employers: int
    top_employers: list[EmployerCount]
    top5_employer_share: float
    work_mode: dict[str, int]        # remote / hybrid / not_stated
    seniority: dict[str, int]        # from job titles: entry / junior / senior / lead / not_stated
    # Market size from Adzuna's own counts (searches with the final plan's settings). Titles can
    # overlap, so the open market is between the largest single-title count and their sum.
    market_total_min: int | None = None
    market_total_max: int | None = None
    sample_complete: bool = True     # False = Adzuna had more matching postings than were fetched (newest first)


class PayMetrics(BaseModel):
    currency: str
    period: str
    postings_total: int
    postings_with_pay: int           # employer-disclosed pay that passed all checks
    share_disclosing: float          # postings_with_pay / postings_total
    median: float | None
    p25: float | None                # lower bound of the middle 50%
    p75: float | None                # upper bound of the middle 50%
    missing: int                     # no salary at all
    predicted_excluded: int          # Adzuna estimates, not disclosed by the employer
    outliers_excluded: int
    unconvertible: int               # currency with no FX rate
    period_conversions: dict[str, int]  # e.g. {"hourly": 12, "monthly": 3} converted to annual first
    currency_converted: int          # postings converted from another currency


class SkillMetrics(BaseModel):
    top_skills: list[SkillStat]
    distinct_skills: int
    postings_with_skills: int
    llm_extracted_postings: int
    lexicon_fallback_postings: int
    ungrounded_dropped: int          # LLM-extracted skills not found in the posting text


class MarketMetrics(BaseModel):
    as_of: str
    batches: int
    demand: DemandMetrics
    pay: PayMetrics
    skills: SkillMetrics
    top_titles: list[TitleCount]                 # most common titles IN THE SAMPLE
    searched_title_counts: list[TitleCount] = []  # Adzuna's count of all postings per searched title


# ===========================================================================
# 3b. The brief - the agent's deliverable
# ===========================================================================
class Insight(BaseModel):
    id: str
    category: Literal["demand", "employers", "pay", "skills", "work_mode", "titles"]
    statement: str                   # written in Python; contains the computed figures
    implication: str = ""            # written by the LLM; may only reuse figures from the facts
    confidence: Confidence
    posting_count: int               # how many postings the statement is based on


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: float                       # 25th percentile
    median: float
    high: float                      # 75th percentile
    sample_size: int
    basis: str


class Recommendations(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: SalaryBand | None
    top_skills: list[SkillStat]


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str
    votes_for: int | None = None     # independent judgement draws that chose this label ...
    votes_total: int | None = None   # ... out of this many valid draws (self-consistency vote)


class QAPair(BaseModel):
    question: str
    answer: str


class QueryRecord(BaseModel):
    title: str
    where: str
    country: str
    max_days_old: int
    returned: int
    total_available: int | None = None  # Adzuna's count of all matching postings for this search
    error: str | None = None
    api_calls: int = 0               # real Adzuna HTTP requests (retries included)
    cache_hits: int = 0              # result pages served from the local cache


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers: list[QAPair]
    plan_review: str | None = None   # the user's decision at the plan-review pause; None = not reviewed
    postings_fetched: int            # raw results returned by all queries
    duplicates_removed: int
    postings_analysed: int
    broaden_attempts: int
    adzuna_api_calls: int = 0        # real Adzuna requests this run (budget: config.ADZUNA_MAX_CALLS_PER_RUN)
    adzuna_cache_hits: int = 0       # result pages answered from .cache/adzuna at no cost
    queries: list[QueryRecord]
    assumptions: list[str]
    warnings: list[str]
    data_source: str = "Adzuna Jobs API"
    model: str
    generated_at: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook | None   # None only when no postings were found
    run_notes: RunNotes
