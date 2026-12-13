"""Plain-Python analysis. Every number in the brief is computed in this module.

There are no LLM calls here. Skill *extraction* is done by the LLM in nodes.py
and passed in as data, but the counting, merging and grounding checks are here.
That keeps every figure deterministic, unit-testable and traceable to postings.

Sections:
  1. helpers (chunking, confidence levels)
  2. dedupe
  3. salary normalisation (period, currency, outliers)
  4. skills (canonical names, grounding check, lexicon fallback)
  5. demand signals (recency, employers, work mode, seniority, titles)
  6. batch aggregation (map-reduce) -> MarketMetrics
  7. number grounding (checks the LLM only reused real figures)
"""

from __future__ import annotations

import html
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import TypeVar

from . import reference as ref
from .schemas import (
    DemandMetrics,
    EmployerCount,
    MarketMetrics,
    PayMetrics,
    SkillMetrics,
    SkillStat,
    TitleCount,
)
from .state import Posting

T = TypeVar("T")


# ===========================================================================
# 1. Helpers
# ===========================================================================
def chunk(items: Sequence[T], size: int) -> list[list[T]]:
    """Split a list into consecutive chunks of at most `size` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def confidence_for(sample_size: int) -> str:
    """Confidence level from the number of postings behind a statement.

    High >= 50 postings, Medium >= 20, Low below that. Simple and explainable:
    the label says how much data supports the figure, not how "sure" a model is.
    """
    if sample_size >= 50:
        return "High"
    if sample_size >= 20:
        return "Medium"
    return "Low"


_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(value: str | None) -> str:
    """Strip HTML tags/entities (Adzuna wraps matches in <strong>) and collapse spaces."""
    text = html.unescape(_TAG_RE.sub(" ", value or ""))
    return " ".join(text.split())


def posting_text(posting: Posting) -> str:
    return f"{posting.get('title', '')}\n{posting.get('description', '')}"


# ===========================================================================
# 2. Dedupe
# ===========================================================================
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(pvt|private|ltd|limited|inc|incorporated|llc|llp|plc|corp|corporation|co|company|gmbh|sa|ag|bv)\b\.?",
    re.I,
)


def _key(text: str | None) -> str:
    """Lower-case, punctuation-free key used to compare titles/locations."""
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", clean_text(text).lower()).split())


_FAMILY_OF_COMPANIES_RE = re.compile(r"\bfamily\s+of\s+companies\b", re.I)


def _base_company_key(name: str | None) -> str:
    """Key with legal suffixes and 'Family of Companies' removed."""
    text = _FAMILY_OF_COMPANIES_RE.sub(" ", clean_text(name))
    return _key(_COMPANY_SUFFIX_RE.sub(" ", text))


# Key of every known employer name -> its display name (reference.EMPLOYER_ALIASES).
_EMPLOYER_CANONICAL: dict[str, str] = {}
for _employer, _names in ref.EMPLOYER_ALIASES.items():
    for _name in [_employer, *_names]:
        _EMPLOYER_CANONICAL[_base_company_key(_name)] = _employer


def company_key(name: str | None) -> str:
    """'Acme Pvt. Ltd.' and 'ACME' -> 'acme', so one employer is counted once.

    Known alternate names merge too: 'J&J Family of Companies' and
    'Johnson & Johnson' share one key (reference.EMPLOYER_ALIASES).
    """
    key = _base_company_key(name)
    canonical = _EMPLOYER_CANONICAL.get(key)
    return _base_company_key(canonical) if canonical else key


def employer_display_name(name: str | None) -> str:
    """Name to show for an employer: the alias table's name if it has one, else the posting's."""
    return _EMPLOYER_CANONICAL.get(_base_company_key(name)) or clean_text(name)


def dedupe_postings(postings: Iterable[Posting]) -> tuple[list[Posting], int]:
    """Remove duplicate postings. Returns (unique postings, number removed).

    1. Same Adzuna id -> duplicate (the same ad found by two title variants).
    2. Same title + company + location -> duplicate (the same job reposted or
       syndicated under a new id). Skipped when the company is unknown, since
       two different anonymous employers can post identical titles.
    The newest copy is kept.
    """
    newest_first = sorted(postings, key=lambda p: p.get("created") or "", reverse=True)
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique: list[Posting] = []
    removed = 0
    for posting in newest_first:
        if posting["id"] in seen_ids:
            removed += 1
            continue
        seen_ids.add(posting["id"])
        company = company_key(posting.get("company"))
        if company and company != "unknown":
            key = (_key(posting.get("title")), company, _key(posting.get("location")))
            if key in seen_keys:
                removed += 1
                continue
            seen_keys.add(key)
        unique.append(posting)
    return unique, removed


# ===========================================================================
# 3. Salary normalisation
# ===========================================================================
def pay_band(currency: str) -> tuple[float, float]:
    """(hourly_max, annual_min) for a currency; derived from USD for unlisted ones."""
    if currency in ref.PAY_BANDS:
        return ref.PAY_BANDS[currency]
    rate = ref.FX_PER_USD.get(currency, 1.0)
    hourly_max, annual_min = ref.PAY_BANDS["USD"]
    return hourly_max * rate, annual_min * rate


def detect_pay_period(amount: float, currency: str, text: str = "") -> tuple[str, str]:
    """Guess whether `amount` is hourly, daily, weekly, monthly or annual pay.

    Returns (period, method). Method is "text" when an explicit cue in the
    posting decided it ("$25/hr", "6 LPA", "per annum"), "magnitude" otherwise.
    If the text contains cues for more than one period we ignore them all
    (they probably describe something else) and fall back to magnitude.
    """
    cues = {period for period, pattern in ref.PERIOD_CUES.items() if pattern.search(text or "")}
    if len(cues) == 1:
        return cues.pop(), "text"
    hourly_max, annual_min = pay_band(currency)
    if amount <= hourly_max:
        return "hourly", "magnitude"
    if amount < annual_min:
        return "monthly", "magnitude"
    return "annual", "magnitude"


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float | None:
    """Convert with the static FX table. None if either currency is unknown."""
    if from_currency == to_currency:
        return amount
    if from_currency not in ref.FX_PER_USD or to_currency not in ref.FX_PER_USD:
        return None
    return amount / ref.FX_PER_USD[from_currency] * ref.FX_PER_USD[to_currency]


def annual_to_period(annual: float, period: str) -> float:
    """Express an annual amount per hour / per month / per year."""
    return annual / ref.PERIOD_TO_ANNUAL[period]


@dataclass(frozen=True)
class SalaryResult:
    status: str                    # ok | missing | predicted | outlier | unconvertible
    annual: float | None = None    # annual pay in the target currency (status == ok)
    period: str | None = None      # period the posting's pay was detected as
    period_method: str | None = None
    currency_converted: bool = False


def normalise_salary(posting: Posting, target_currency: str) -> SalaryResult:
    """Turn one posting's salary fields into a single annual figure in one currency.

    Rules (each is recorded in the run notes when it affects the data):
    - No salary_min/max                    -> "missing" (counted, not imputed).
    - salary_is_predicted (Adzuna estimate) -> "predicted": excluded because the
      employer did not disclose it; using it would mix estimates with real pay.
    - A range is represented by its midpoint; a single bound by itself.
    - Period detected from text cues, else magnitude, then annualised
      (hourly x 2080, daily x 260, weekly x 52, monthly x 12).
    - Implausible annual values are "outlier" (data-entry errors).
    - Then converted to the target currency.
    """
    values = [v for v in (posting.get("salary_min"), posting.get("salary_max")) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return SalaryResult("missing")
    if posting.get("salary_is_predicted"):
        return SalaryResult("predicted")

    point = sum(values) / len(values)
    local = posting.get("currency") or target_currency
    period, method = detect_pay_period(point, local, posting_text(posting))
    annual_local = point * ref.PERIOD_TO_ANNUAL[period]

    _, annual_min = pay_band(local)
    if not (annual_min * ref.OUTLIER_LOW_FACTOR <= annual_local <= annual_min * ref.OUTLIER_HIGH_FACTOR):
        return SalaryResult("outlier", period=period, period_method=method)

    converted = convert_currency(annual_local, local, target_currency)
    if converted is None:
        return SalaryResult("unconvertible", period=period, period_method=method)
    return SalaryResult("ok", converted, period, method, currency_converted=(local != target_currency))


def quartiles(values: Sequence[float]) -> tuple[float, float, float] | None:
    """(p25, median, p75) using the inclusive method; None for an empty list."""
    if not values:
        return None
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


# ===========================================================================
# 4. Skills
# ===========================================================================
def skill_key(name: str) -> str:
    """Spelling-insensitive key: 'Power-BI' / 'power bi' / 'PowerBI' -> 'powerbi'."""
    return re.sub(r"[^a-z0-9+#]", "", name.lower())


# Reverse index: key of every alias -> canonical display name.
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in ref.SKILL_ALIASES.items():
    for _alias in [_canonical, *_aliases]:
        _ALIAS_TO_CANONICAL[skill_key(_alias)] = _canonical


_GENERIC_SKILL_KEYS = {skill_key(term) for term in ref.GENERIC_SKILL_TERMS}
_SMALL_WORDS = {"a", "an", "and", "as", "for", "in", "of", "on", "or", "the", "to", "with"}


def is_generic_skill(name: str) -> bool:
    """True for broad fields ('AI', 'Data Analytics') and industries ('Banking domain'),
    which are not counted as skills (reference.GENERIC_SKILL_TERMS)."""
    return skill_key(name) in _GENERIC_SKILL_KEYS or bool(ref.DOMAIN_TERM_RE.search(name.strip()))


def _tidy_case(name: str) -> str:
    """'data pipelines' -> 'Data Pipelines', so an all-lowercase phrase displays like the others.
    Anything with capitals, digits or symbols ('dbt', 'C++', 'iOS') is left exactly as written."""
    if " " not in name or not re.fullmatch(r"[a-z][a-z \-]*", name):
        return name
    words = name.split(" ")
    return " ".join(w if i and w in _SMALL_WORDS else w[:1].upper() + w[1:] for i, w in enumerate(words))


def canonical_skill(name: str) -> str | None:
    """Canonical display name for a skill, merging known variants.

    'postgres', 'Postgres', 'PostgreSQL' -> 'PostgreSQL'. Unknown skills keep the
    spelling they were given (case/punctuation variants still merge by key when
    counted); an all-lowercase phrase is shown in title case. Returns None for
    empty or implausibly long strings, and for broad terms that are not skills
    ('AI', 'Application Development', 'Banking domain').
    """
    raw = " ".join((name or "").split()).strip(" .,;:-")
    if not raw or len(raw) > 40 or not skill_key(raw):
        return None
    known = _ALIAS_TO_CANONICAL.get(skill_key(raw))
    if known:
        return known  # checked first, so a listed skill is never treated as generic
    if is_generic_skill(raw):
        return None
    return _tidy_case(raw)


@lru_cache(maxsize=4096)
def _mention_pattern(term: str) -> re.Pattern[str]:
    """Regex that finds `term` as a whole word, tolerant of spaces/hyphens/dots.

    'power bi' also matches 'Power-BI' and 'PowerBI'. Terms with symbols
    (C++, C#, .NET, CI/CD) are matched literally.
    """
    term = term.lower().strip()
    if re.search(r"[+#./&]", term):
        body = re.escape(term)
    else:
        body = r"[\s\-_.]*".join(re.escape(tok) for tok in re.split(r"[\s\-_.]+", term) if tok)
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


def skill_mentioned(skill: str, text: str) -> bool:
    """Grounding check: is this skill (or a known alias of it) written in the text?"""
    canonical = canonical_skill(skill)
    if canonical is None:
        return False
    forms = {skill, canonical, *ref.SKILL_ALIASES.get(canonical, [])}
    low = text.lower()
    return any(_mention_pattern(form).search(low) for form in forms if form.strip())


def ground_skills(skills: Iterable[str], text: str) -> tuple[list[str], int]:
    """Keep only LLM-extracted skills that actually appear in the posting text.

    Returns (canonical skills, each once; number dropped). This is the guard
    against the model "inventing" a skill that the posting never mentions.
    """
    kept: dict[str, str] = {}
    dropped = 0
    for skill in skills:
        canonical = canonical_skill(skill)
        if canonical is None:
            continue
        if skill_mentioned(skill, text):
            kept.setdefault(skill_key(canonical), canonical)
        else:
            dropped += 1
    return list(kept.values()), dropped


def lexicon_skills(text: str) -> list[str]:
    """Fallback extractor: scan for known skills when the LLM extraction fails.

    Skips spellings that are ordinary words ("go", "excel"), because a text scan
    cannot tell them apart from the skill.
    """
    low = text.lower()
    found = []
    for canonical, aliases in ref.SKILL_ALIASES.items():
        forms = [f for f in {canonical.lower(), *aliases} if f not in ref.AMBIGUOUS_IN_PROSE]
        if any(_mention_pattern(form).search(low) for form in forms):
            found.append(canonical)
    return found


# ===========================================================================
# 5. Demand signals
# ===========================================================================
def parse_created(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def age_in_days(created: str | None, as_of: datetime) -> float | None:
    dt = parse_created(created)
    if dt is None:
        return None
    return max(0.0, (as_of - dt).total_seconds() / 86400)


_REMOTE_RE = re.compile(r"\bremote\b|work from home|\bwfh\b|home[- ]based|\btelecommut", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)


def detect_work_mode(text: str) -> str:
    """remote / hybrid / not_stated. Adzuna has no work-mode field, so we read the text.
    Absence of a keyword does not prove on-site, hence "not_stated"."""
    if _HYBRID_RE.search(text):
        return "hybrid"
    if _REMOTE_RE.search(text):
        return "remote"
    return "not_stated"


_SENIORITY_PATTERNS = [
    ("entry", re.compile(r"\b(intern|internship|trainee|graduate|fresher|entry[- ]level)\b", re.I)),
    ("lead", re.compile(r"\b(lead|principal|staff|head|director|manager|architect)\b", re.I)),
    ("senior", re.compile(r"\b(senior|sr)\b\.?", re.I)),
    ("junior", re.compile(r"\b(junior|jr|associate)\b\.?", re.I)),
]


def detect_seniority(title: str) -> str:
    for label, pattern in _SENIORITY_PATTERNS:
        if pattern.search(title):
            return label
    return "not_stated"


def market_size(queries: Sequence[dict], *, country: str, where: str, max_days_old: int) -> tuple[int | None, int | None, bool, list[TitleCount]]:
    """Open-market size from Adzuna's own counts, as (min, max, sample complete?, count per title).

    Each search reports how many postings match it in total (`total_available`),
    while we fetch only the newest page or two. Only searches with the final
    plan's settings count (after broadening, the widest ones). One posting can
    match several titles, so the market is at least the largest single-title
    count and at most their sum. The sample is complete only if every one of
    those searches returned everything Adzuna had.
    """
    final = [q for q in queries
             if q.get("total_available") is not None and q["country"] == country
             and q["where"].strip().lower() == where.strip().lower() and q["max_days_old"] == max_days_old]
    if not final:
        return None, None, True, []
    by_title: dict[str, tuple[str, int]] = {}
    for q in final:
        key = q["title"].strip().lower()
        if key not in by_title or q["total_available"] > by_title[key][1]:
            by_title[key] = (q["title"], int(q["total_available"]))
    counts = sorted(by_title.values(), key=lambda tc: -tc[1])
    complete = all(q["returned"] >= q["total_available"] for q in final)
    titles = [TitleCount(title=t, postings=n) for t, n in counts]
    return max(n for _, n in counts), sum(n for _, n in counts), complete, titles


def display_title(title: str) -> str:
    """Tidy a job title for counting: drop bracketed bits and trailing ' - City'."""
    text = clean_text(title)
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    text = re.split(r"\s+[-|/–]\s+", text)[0]
    return " ".join(text.split()).strip(" ,-")


# ===========================================================================
# 6. Batch aggregation (map-reduce)
# ===========================================================================
@dataclass
class BatchAggregate:
    """Everything needed to compute the metrics for a set of postings.

    All fields are counters or lists, so two aggregates can be merged exactly
    (`merge`). That is why batching never changes the numbers: the median is
    computed once at the end from the merged list of salaries.
    """

    postings: int = 0
    ages: list[float] = field(default_factory=list)
    undated: int = 0
    employers: Counter = field(default_factory=Counter)
    employer_names: dict[str, str] = field(default_factory=dict)
    titles: Counter = field(default_factory=Counter)
    title_names: dict[str, str] = field(default_factory=dict)
    work_modes: Counter = field(default_factory=Counter)
    seniority: Counter = field(default_factory=Counter)
    salaries: list[float] = field(default_factory=list)       # annual, target currency
    salary_status: Counter = field(default_factory=Counter)
    period_conversions: Counter = field(default_factory=Counter)
    currency_converted: int = 0
    skills: Counter = field(default_factory=Counter)
    skill_names: dict[str, str] = field(default_factory=dict)
    postings_with_skills: int = 0
    skill_sources: Counter = field(default_factory=Counter)  # llm / lexicon
    ungrounded_dropped: int = 0

    def merge(self, other: BatchAggregate) -> BatchAggregate:
        return BatchAggregate(
            postings=self.postings + other.postings,
            ages=self.ages + other.ages,
            undated=self.undated + other.undated,
            employers=self.employers + other.employers,
            employer_names={**other.employer_names, **self.employer_names},
            titles=self.titles + other.titles,
            title_names={**other.title_names, **self.title_names},
            work_modes=self.work_modes + other.work_modes,
            seniority=self.seniority + other.seniority,
            salaries=self.salaries + other.salaries,
            salary_status=self.salary_status + other.salary_status,
            period_conversions=self.period_conversions + other.period_conversions,
            currency_converted=self.currency_converted + other.currency_converted,
            skills=self.skills + other.skills,
            skill_names={**other.skill_names, **self.skill_names},
            postings_with_skills=self.postings_with_skills + other.postings_with_skills,
            skill_sources=self.skill_sources + other.skill_sources,
            ungrounded_dropped=self.ungrounded_dropped + other.ungrounded_dropped,
        )


def aggregate_batch(
    postings: Sequence[Posting],
    skills_by_posting: dict[str, list[str]],
    target_currency: str,
    as_of: datetime,
    *,
    skill_sources: dict[str, str] | None = None,
    ungrounded_dropped: int = 0,
) -> BatchAggregate:
    """Map step: summarise one batch of postings into mergeable counters."""
    agg = BatchAggregate(postings=len(postings), ungrounded_dropped=ungrounded_dropped)
    for p in postings:
        text = posting_text(p)

        # Age is measured from when the posting was fetched (cached pages keep their
        # original fetch time), so re-running on cached data gives the same recency.
        age = age_in_days(p.get("created"), parse_created(p.get("fetched_at")) or as_of)
        if age is None:
            agg.undated += 1
        else:
            agg.ages.append(age)

        ckey = company_key(p.get("company"))
        if ckey and ckey != "unknown":
            agg.employers[ckey] += 1
            agg.employer_names.setdefault(ckey, employer_display_name(p.get("company")))

        title = display_title(p.get("title", ""))
        if title:
            tkey = title.lower()
            agg.titles[tkey] += 1
            agg.title_names.setdefault(tkey, title)

        agg.work_modes[detect_work_mode(text)] += 1
        agg.seniority[detect_seniority(p.get("title", ""))] += 1

        salary = normalise_salary(p, target_currency)
        agg.salary_status[salary.status] += 1
        if salary.status == "ok" and salary.annual is not None:
            agg.salaries.append(salary.annual)
            if salary.period != "annual":
                agg.period_conversions[salary.period] += 1
            if salary.currency_converted:
                agg.currency_converted += 1

        # Skills: a set per posting, so a skill mentioned 3 times counts once.
        posting_skills = {skill_key(s): s for s in skills_by_posting.get(p["id"], []) if skill_key(s)}
        if posting_skills:
            agg.postings_with_skills += 1
        for key, name in posting_skills.items():
            agg.skills[key] += 1
            agg.skill_names.setdefault(key, name)
        if skill_sources and p["id"] in skill_sources:
            agg.skill_sources[skill_sources[p["id"]]] += 1
    return agg


def finalise_metrics(
    agg: BatchAggregate,
    *,
    currency: str,
    period: str,
    as_of: datetime,
    batches: int,
    top_n_skills: int = 15,
) -> MarketMetrics:
    """Reduce step: turn the merged aggregate into the final MarketMetrics."""
    total = agg.postings
    share = (lambda n: round(n / total, 4)) if total else (lambda n: 0.0)

    # --- demand ---
    top_employers = [
        EmployerCount(name=agg.employer_names[k], postings=n) for k, n in agg.employers.most_common(10)
    ]
    top5 = sum(e.postings for e in top_employers[:5])
    demand = DemandMetrics(
        total_postings=total,
        within_7_days=sum(1 for a in agg.ages if a <= 7),
        within_14_days=sum(1 for a in agg.ages if a <= 14),
        within_30_days=sum(1 for a in agg.ages if a <= 30),
        undated=agg.undated,
        median_age_days=round(statistics.median(agg.ages), 1) if agg.ages else None,
        distinct_employers=len(agg.employers),
        top_employers=top_employers,
        top5_employer_share=share(top5),
        work_mode={k: agg.work_modes.get(k, 0) for k in ("remote", "hybrid", "not_stated")},
        seniority={k: agg.seniority.get(k, 0) for k in ("entry", "junior", "senior", "lead", "not_stated")},
    )

    # --- pay (converted from annual to the requested period at the very end) ---
    q = quartiles(sorted(agg.salaries))
    to_period = (lambda v: round(annual_to_period(v, period), 2)) if q else (lambda v: None)
    pay = PayMetrics(
        currency=currency,
        period=period,
        postings_total=total,
        postings_with_pay=len(agg.salaries),
        share_disclosing=share(len(agg.salaries)),
        median=to_period(q[1]) if q else None,
        p25=to_period(q[0]) if q else None,
        p75=to_period(q[2]) if q else None,
        missing=agg.salary_status.get("missing", 0),
        predicted_excluded=agg.salary_status.get("predicted", 0),
        outliers_excluded=agg.salary_status.get("outlier", 0),
        unconvertible=agg.salary_status.get("unconvertible", 0),
        period_conversions=dict(agg.period_conversions),
        currency_converted=agg.currency_converted,
    )

    # --- skills ---
    top_skills = [
        SkillStat(name=agg.skill_names[k], postings=n, share=share(n))
        for k, n in sorted(agg.skills.items(), key=lambda kv: (-kv[1], agg.skill_names[kv[0]].lower()))[:top_n_skills]
    ]
    skills = SkillMetrics(
        top_skills=top_skills,
        distinct_skills=len(agg.skills),
        postings_with_skills=agg.postings_with_skills,
        llm_extracted_postings=agg.skill_sources.get("llm", 0),
        lexicon_fallback_postings=agg.skill_sources.get("lexicon", 0),
        ungrounded_dropped=agg.ungrounded_dropped,
    )

    titles = [TitleCount(title=agg.title_names[k], postings=n) for k, n in agg.titles.most_common(8)]

    return MarketMetrics(
        as_of=as_of.date().isoformat(),
        batches=batches,
        demand=demand,
        pay=pay,
        skills=skills,
        top_titles=titles,
    )


# ===========================================================================
# 7. Number grounding for LLM-written text
# ===========================================================================
_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
# Small whole numbers ("top 3 skills", "one in 5") are allowed without a source.
ALWAYS_ALLOWED_NUMBERS = {float(n) for n in range(0, 11)}


def numbers_in(text: str) -> set[float]:
    """All numbers written in a text, as floats ('1,200,000' -> 1200000.0)."""
    return {float(m.replace(",", "")) for m in _NUMBER_RE.findall(text or "")}


def ungrounded_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in LLM-written `text` that do not appear in the facts it was given.

    Used to reject (and retry) any judgement text where the model made up or
    recomputed a figure instead of copying one that Python computed.
    """
    bad = []
    for raw in _NUMBER_RE.findall(text or ""):
        value = float(raw.replace(",", ""))
        if value not in allowed and value not in ALWAYS_ALLOWED_NUMBERS:
            bad.append(raw)
    return bad
