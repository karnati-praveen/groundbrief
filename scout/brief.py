"""Turn computed metrics into the brief (Pydantic -> JSON and Markdown).

Split of responsibilities:
- Python writes every insight *statement* (with its figures), its confidence
  and its posting count, and the salary band and top skills.
- The LLM adds judgement on top (BriefJudgement): summary, one-line
  implication per insight, which title to advertise, and the hiring outlook.
- validate_judgement() rejects LLM text that uses a figure not in the facts,
  picks a title that is not a candidate, or refers to unknown insights.
"""

from __future__ import annotations

import re
from collections import Counter

from . import config
from .analysis import confidence_for, detect_seniority, numbers_in, ungrounded_numbers
from .schemas import (
    BriefJudgement,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketMetrics,
    QAPair,
    QueryRecord,
    Recommendations,
    RunNotes,
    SalaryBand,
)

PERIOD_WORD = {"annual": "year", "monthly": "month", "hourly": "hour"}


# ---------------------------------------------------------------------------
# Formatting (used for both the facts given to the LLM and the Markdown)
# ---------------------------------------------------------------------------
def money(value: float | None, currency: str, period: str) -> str:
    if value is None:
        return "n/a"
    return f"{currency} {value:,.2f}" if period == "hourly" else f"{currency} {value:,.0f}"


def pct(numerator: float, denominator: float) -> str:
    return f"{round(100 * numerator / denominator)}%" if denominator else "0%"


def count_range(low: int, high: int) -> str:
    """'1,264' or '1,264 to 1,641'."""
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


# ---------------------------------------------------------------------------
# Insights (deterministic)
# ---------------------------------------------------------------------------
def build_insights(m: MarketMetrics, *, role: str, location: str, days: int) -> list[Insight]:
    """One insight per signal, each with the figures, a confidence level and a posting count."""
    d, p, s = m.demand, m.pay, m.skills
    n = d.total_postings
    if n == 0:
        return []
    # Sampled = Adzuna had more matching postings than we fetched (newest first, one page or two per title).
    sampled = d.market_total_min is not None and not d.sample_complete
    if sampled:
        overlap = " (from the largest single-title count to the sum over titles, which can overlap)" if d.market_total_min != d.market_total_max else ""
        volume = (f"Adzuna lists {count_range(d.market_total_min, d.market_total_max)} open postings for {role} in {location} "
                  f"from the last {days} days{overlap}. This brief analyses the newest {n:,} unique postings, "
                  f"from {d.distinct_employers:,} different employers.")
    else:
        volume = (f"{n:,} unique postings for {role} in {location} from the last {days} days, "
                  f"posted by {d.distinct_employers:,} different employers.")
    recency = (f"{d.within_7_days:,} of {n:,} postings ({pct(d.within_7_days, n)}) were posted in the last 7 days "
               f"and {d.within_14_days:,} ({pct(d.within_14_days, n)}) in the last 14 days.")
    if sampled:
        recency += " Postings were fetched newest first, so this describes the sample, not how fresh the whole market is."
    insights = [
        Insight(id="demand_volume", category="demand", statement=volume, confidence=confidence_for(n), posting_count=n),
        Insight(
            id="demand_recency",
            category="demand",
            statement=recency,
            confidence="Low" if sampled else confidence_for(n - d.undated),
            posting_count=n - d.undated,
        ),
    ]
    if d.top_employers:
        top = ", ".join(f"{e.name} ({e.postings})" for e in d.top_employers[:5])
        insights.append(
            Insight(
                id="top_employers",
                category="employers",
                statement=f"Top employers by postings: {top}. The top 5 account for {round(d.top5_employer_share * 100)}% of postings.",
                confidence=confidence_for(n),
                posting_count=n,
            )
        )
    period_word = PERIOD_WORD[p.period]
    if p.postings_with_pay and p.median is not None:
        insights.append(
            Insight(
                id="pay_range",
                category="pay",
                statement=f"Median advertised pay is {money(p.median, p.currency, p.period)} per {period_word}; "
                f"the middle 50% runs from {money(p.p25, p.currency, p.period)} to {money(p.p75, p.currency, p.period)}. "
                f"Based on {p.postings_with_pay:,} postings that disclose pay ({pct(p.postings_with_pay, n)} of all postings).",
                confidence=confidence_for(p.postings_with_pay),
                posting_count=p.postings_with_pay,
            )
        )
    else:
        insights.append(
            Insight(
                id="pay_range",
                category="pay",
                statement=f"None of the {n:,} postings disclosed usable pay (Adzuna's own estimates are excluded), "
                "so no pay range can be given.",
                confidence="Low",
                posting_count=0,
            )
        )
    if s.top_skills:
        # Shares are taken over the postings whose snippet names any skill: Adzuna returns only
        # ~500 characters of each ad, so many snippets list no skills at all, and a share of ALL
        # postings ("SQL 9%") would mostly measure snippet length, not what employers ask for.
        named = s.postings_with_skills
        top_skills = ", ".join(f"{k.name} in {k.postings:,} ({pct(k.postings, named)})" for k in s.top_skills[:6])
        insights.append(
            Insight(
                id="top_skills",
                category="skills",
                statement=f"Only {named:,} of {n:,} postings name any skill in the snippet Adzuna returns; "
                f"among those, the most requested are {top_skills}.",
                confidence=confidence_for(s.postings_with_skills),
                posting_count=s.postings_with_skills,
            )
        )
    remote, hybrid = d.work_mode.get("remote", 0), d.work_mode.get("hybrid", 0)
    if remote or hybrid:
        parts = []
        if remote:
            parts.append(f"{remote:,} postings ({pct(remote, n)}) mention remote work")
        if hybrid:
            parts.append(f"{hybrid:,} postings ({pct(hybrid, n)}) mention hybrid work")
        rest = n - remote - hybrid
        insights.append(
            Insight(
                id="work_mode",
                category="work_mode",
                statement=" and ".join(parts) + (f"; {rest:,} do not state a work mode." if rest else "."),
                confidence=confidence_for(n),
                posting_count=n,
            )
        )
    if m.top_titles or m.searched_title_counts:
        parts = []
        if len(m.searched_title_counts) > 1:  # which wording employers use most, across the whole market
            parts.append("Adzuna's count of open postings per searched title: "
                         + ", ".join(f"{t.title} {t.postings:,}" for t in m.searched_title_counts) + ".")
        if m.top_titles:
            parts.append("Most common exact titles in the analysed postings: "
                         + ", ".join(f"{t.title} ({t.postings})" for t in m.top_titles[:5]) + ".")
        insights.append(
            Insight(id="titles", category="titles", statement=" ".join(parts), confidence=confidence_for(n), posting_count=n)
        )
    return insights


_LEVEL_SUFFIX_RE = re.compile(r"\b(?:i{1,3}|iv|level\s*\d)\s*$", re.I)   # "Software Engineer II", "Analyst Level 2"


def title_candidates(m: MarketMetrics, plan_titles: list[str], seniority: str | None = None) -> list[str]:
    """Titles the LLM may recommend: the searched titles, then the most common titles in the sample.

    The searched titles are the plan the user saw, so they always stay. With no seniority in
    the request, sample titles with a seniority word ('Senior', 'Entry Level', 'Lead') or a
    level code ('II') are left out: recommending one would change the role asked for.
    """
    seen, out = set(), []
    sample = [t.title for t in m.top_titles[:6]
              if seniority or (detect_seniority(t.title) == "not_stated" and not _LEVEL_SUFFIX_RE.search(t.title))]
    for title in list(plan_titles) + sample:
        if title.lower() not in seen:
            seen.add(title.lower())
            out.append(title)
    return out


def facts_prompt(m: MarketMetrics, insights: list[Insight], candidates: list[str], request: dict) -> str:
    """The user message for the judgement step. Its numbers are the only allowed numbers."""
    d = m.demand
    seniority = ", ".join(f"{k}: {v}" for k, v in d.seniority.items() if v)
    counts = {t.title.lower(): t.postings for t in m.top_titles}
    market = {t.title.lower(): t.postings for t in m.searched_title_counts}

    def candidate_line(title: str) -> str:
        if title.lower() in market:
            return f"- {title} (Adzuna lists {market[title.lower()]:,} open postings with this title)"
        if title.lower() in counts:
            return f"- {title} ({counts[title.lower()]} postings in the analysed sample)"
        return f"- {title} (search variant)"

    lines = [
        f"REQUEST: {request['role']} in {request['location']}"
        + (f", seniority {request['seniority']}" if request.get("seniority") else "")
        + f", work mode {request['work_mode']}",
        f"DATA AS OF: {m.as_of}",
        "",
        "FACTS:",
        *[f"[{i.id}] {i.statement} (confidence {i.confidence})" for i in insights],
        f"[seniority_mix] Seniority words in titles: {seniority or 'none'}.",
        "",
        "TITLE CANDIDATES:",
        *[candidate_line(t) for t in candidates],
    ]
    return "\n".join(lines)


# Sizes written in words ("mid six figures", "over a thousand") are figures too, but the
# digit-based grounding check cannot see them, so they are refused outright.
_WORDED_SIZE_RE = re.compile(
    r"\b(?:hundreds?|thousands?|millions?|billions?|lakhs?|crores?|(?:four|five|six|seven|eight)[- ]figures?)\b", re.I
)


def validate_judgement(j: BriefJudgement, *, allowed_numbers: set[float], insight_ids: set[str], candidates: list[str]) -> list[str]:
    """Problems with the LLM's judgement; each one triggers a retry with feedback."""
    problems = []
    if j.recommended_title.strip().lower() not in {c.lower() for c in candidates}:
        problems.append(f"recommended_title must be one of: {candidates}")
    unknown = [imp.insight_id for imp in j.implications if imp.insight_id not in insight_ids]
    if unknown:
        problems.append(f"unknown insight ids {unknown}; valid ids are {sorted(insight_ids)}")
    texts = [j.summary, j.title_rationale, j.outlook_reason, *[imp.implication for imp in j.implications]]
    bad = sorted({num for text in texts for num in ungrounded_numbers(text, allowed_numbers)})
    if bad:
        problems.append(
            f"these figures do not appear in FACTS: {bad}. Use only figures from FACTS, written exactly as there, or none."
        )
    worded = sorted({w.lower() for text in texts for w in _WORDED_SIZE_RE.findall(text)})
    if worded:
        problems.append(
            f"sizes written in words {worded} cannot be checked against FACTS; copy the figure from FACTS or leave the size out."
        )
    if "\n" in j.outlook_reason.strip() or len(j.outlook_reason) > 240:
        problems.append("outlook_reason must be a single line under 240 characters")
    if not j.summary.strip() or len(j.summary) > 1000:
        problems.append("summary must be 2-3 sentences")
    return problems


def allowed_numbers_for(prompt: str) -> set[float]:
    return numbers_in(prompt)


def majority_outlook(judgements: list[BriefJudgement]) -> tuple[BriefJudgement, int]:
    """Self-consistency vote over independent judgement draws.

    The outlook is the label most draws chose; a tie goes to the label of the
    earliest draw. Returns the first draw with that label (its summary, title and
    implications are used) and how many draws chose it.
    """
    counts = Counter(j.outlook_label for j in judgements)
    top = max(counts.values())
    chosen = next(j for j in judgements if counts[j.outlook_label] == top)
    return chosen, top


def _squash(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .\"'")


def drop_flagged_sentences(j: BriefJudgement, claims: list) -> tuple[BriefJudgement, list[str], list]:
    """Remove the sentences that carry claims still flagged after the rewrite.

    A flagged phrase in the summary loses its sentence (if another sentence is left);
    in an implication, the implication goes. A phrase in the one-line title rationale
    or outlook reason cannot be cut, so it is returned in `kept` and reported.
    Returns (judgement, removed sentences, kept claims).
    """
    sentences = re.split(r"(?<=[.!?])\s+", j.summary.strip())
    implications = list(j.implications)
    removed, kept = [], []
    for claim in claims:
        phrase = _squash(claim.text)
        hit = next((s for s in sentences if phrase and phrase in _squash(s)), None)
        if hit is not None and len(sentences) > 1:
            sentences.remove(hit)
            removed.append(hit)
            continue
        imp = next((i for i in implications if phrase and phrase in _squash(i.implication)), None)
        if imp is not None:
            implications.remove(imp)
            removed.append(imp.implication)
            continue
        kept.append(claim)
    return j.model_copy(update={"summary": " ".join(sentences), "implications": implications}), removed, kept


def fallback_judgement(insights: list[Insight], candidates: list[str], role: str) -> BriefJudgement:
    """Used when the LLM judgement fails: built only from computed statements."""
    lead = [i.statement for i in insights if i.id in ("demand_volume", "pay_range")]
    return BriefJudgement(
        summary=" ".join(lead) or f"No postings were found for {role}.",
        recommended_title=candidates[0] if candidates else role,
        title_rationale="First searched title (rule-based fallback).",
        implications=[],
        outlook_label="Competitive",
        outlook_reason="Default label: the model's judgement was unavailable, so review the insights before relying on it.",
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def recommended_skills(m: MarketMetrics) -> list:
    """Skills to lead the job description with: those named in at least 2 postings.

    A skill seen in one posting is that employer's need, not a market signal. If fewer
    than 3 skills reach 2 postings (a thin sample), the plain top list is used instead.
    """
    repeated = [k for k in m.skills.top_skills if k.postings >= 2]
    chosen = repeated if len(repeated) >= 3 else m.skills.top_skills
    return chosen[: config.TOP_SKILLS_IN_BRIEF]


def salary_band(m: MarketMetrics) -> SalaryBand | None:
    p = m.pay
    if p.postings_with_pay < config.MIN_SALARY_SAMPLE_FOR_BAND or p.median is None:
        return None
    return SalaryBand(
        currency=p.currency,
        period=p.period,
        low=p.p25,
        median=p.median,
        high=p.p75,
        sample_size=p.postings_with_pay,
        basis=f"Middle 50% (25th-75th percentile) of pay disclosed in {p.postings_with_pay} postings; "
        "a range counts as its midpoint.",
    )


def assemble_brief(
    *,
    state: dict,
    metrics: MarketMetrics,
    insights: list[Insight],
    judgement: BriefJudgement | None,
    model_name: str,
    generated_at: str,
    outlook_votes: tuple[int, int] | None = None,
) -> MarketBrief:
    request = state["request"]
    implications = {imp.insight_id: imp.implication for imp in (judgement.implications if judgement else [])}
    final_insights = [i.model_copy(update={"implication": implications.get(i.id, "")}) for i in insights]

    queries = state.get("queries_run", [])
    clarifications = state.get("clarifications", [])
    run_notes = RunNotes(
        questions_asked=list(state.get("ambiguity", {}).get("questions", [])) if clarifications else [],
        answers=[QAPair(**qa) for qa in clarifications],
        plan_review=state.get("plan_review"),
        postings_fetched=sum(q["returned"] for q in queries),
        duplicates_removed=state.get("duplicates_removed", 0),
        postings_analysed=metrics.demand.total_postings,
        broaden_attempts=state.get("broaden_attempts", 0),
        adzuna_api_calls=state.get("adzuna_api_calls", 0),
        adzuna_cache_hits=state.get("adzuna_cache_hits", 0),
        queries=[QueryRecord(**q) for q in queries],
        assumptions=list(dict.fromkeys(state.get("notes", []))),
        warnings=list(dict.fromkeys(state.get("warnings", []))),
        model=model_name,
        generated_at=generated_at,
    )
    if judgement is None:  # no postings at all
        summary = "No postings were retrieved, so no market brief could be produced. See the run notes for details."
        recommendations = Recommendations(job_title=request["role"], title_rationale="No data.", salary_band=None, top_skills=[])
        outlook = None
    else:
        summary = judgement.summary.strip()
        recommendations = Recommendations(
            job_title=judgement.recommended_title.strip(),
            title_rationale=judgement.title_rationale.strip(),
            salary_band=salary_band(metrics),
            top_skills=recommended_skills(metrics),
        )
        votes_for, votes_total = outlook_votes or (None, None)
        outlook = HiringOutlook(label=judgement.outlook_label, reason=judgement.outlook_reason.strip(),
                                votes_for=votes_for, votes_total=votes_total)
    return MarketBrief(
        role=request["role"],
        location=request["location"],
        summary=summary,
        insights=final_insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=run_notes,
    )


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def render_markdown(brief: MarketBrief) -> str:
    r, notes = brief.recommendations, brief.run_notes
    out = [
        f"# Talent market brief: {brief.role}, {brief.location}",
        "",
        f"_Generated {notes.generated_at} from {notes.postings_analysed:,} postings ({notes.data_source}). "
        f"Model: {notes.model}._",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Hiring outlook",
        "",
    ]
    if brief.hiring_outlook:
        o = brief.hiring_outlook
        agreed = f" ({o.votes_for} of {o.votes_total} independent model runs chose this label)" if (o.votes_total or 0) > 1 else ""
        out += [f"**{o.label}**{agreed}: {o.reason}", ""]
    else:
        out += ["Not assessed: no postings were retrieved.", ""]

    out += ["## Insights", ""]
    if brief.insights:
        out += ["| Insight | Confidence | Postings |", "|---|---|---|"]
        for i in brief.insights:
            text = i.statement + (f"<br>_{i.implication}_" if i.implication else "")
            out.append(f"| {text.replace('|', '/')} | {i.confidence} | {i.posting_count:,} |")
    else:
        out.append("No insights: no postings to analyse.")
    out.append("")

    out += ["## Recommendations", "", f"- **Job title:** {r.job_title}. {r.title_rationale}"]
    if r.salary_band:
        b = r.salary_band
        out.append(
            f"- **Salary band:** {money(b.low, b.currency, b.period)} to {money(b.high, b.currency, b.period)} "
            f"per {PERIOD_WORD[b.period]} (median {money(b.median, b.currency, b.period)}). {b.basis}"
        )
    else:
        out.append(
            f"- **Salary band:** not recommended: fewer than {config.MIN_SALARY_SAMPLE_FOR_BAND} postings disclosed usable pay."
        )
    if r.top_skills:
        skills = ", ".join(f"{s.name} ({s.postings} posting{'' if s.postings == 1 else 's'})" for s in r.top_skills)
        out.append(f"- **Top skills to lead the job description with:** {skills}")
    out.append("")

    out += [
        "## Run notes",
        "",
        f"- Postings fetched: {notes.postings_fetched:,}; duplicates removed: {notes.duplicates_removed:,}; "
        f"analysed: {notes.postings_analysed:,}",
        f"- Broadening attempts: {notes.broaden_attempts}",
        f"- Adzuna API calls: {notes.adzuna_api_calls} (cap {config.ADZUNA_MAX_CALLS_PER_RUN} per run); "
        f"result pages from cache: {notes.adzuna_cache_hits}",
    ]
    if notes.questions_asked:
        out.append("- Clarifying questions:")
        out += [f"  - Q: {qa.question}  \n    A: {qa.answer}" for qa in notes.answers]
    else:
        out.append("- Clarifying questions: none needed")
    out.append(f"- Search plan review: {notes.plan_review or 'not requested (the plan ran as the model wrote it)'}")
    if notes.queries:
        out += [
            "- Queries:",
            "",
            "  | Title | Where | Country | Days | Adzuna total | Returned | API calls | Cached pages | Error |",
            "  |---|---|---|---|---|---|---|---|---|",
        ]
        out += [
            f"  | {q.title} | {q.where or '(whole country)'} | {q.country} | {q.max_days_old} "
            f"| {'' if q.total_available is None else f'{q.total_available:,}'} | {q.returned} "
            f"| {q.api_calls} | {q.cache_hits} | {q.error or ''} |"
            for q in notes.queries
        ]
        out.append("")
    if notes.assumptions:
        out.append("- Assumptions:")
        out += [f"  - {a}" for a in notes.assumptions]
    if notes.warnings:
        out.append("- Warnings:")
        out += [f"  - {w}" for w in notes.warnings]
    return "\n".join(out) + "\n"
