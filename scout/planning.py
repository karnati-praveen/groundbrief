"""Pure helper functions for the intake, clarify, plan, fetch and broaden steps.

These hold the deterministic rules around the LLM: checking its output,
clamping numbers to safe ranges, falling back when it fails, and deciding how
to broaden a search. No I/O and no LLM calls, so everything here is unit-tested.
"""

from __future__ import annotations

import math
from typing import Any

from . import config
from . import reference as ref
from .schemas import ScoutRequest, SearchPlanDraft
from .state import QA, Plan, QueryLog, Request


# ===========================================================================
# Ambiguity (intake)
# ===========================================================================
def heuristic_ambiguity(request: ScoutRequest) -> list[str]:
    """Rule-based ambiguity check. Returns reasons (empty list = clear).

    Runs alongside the LLM check so obvious cases are caught even if the model
    is unavailable, and so the routing decision is testable without a model.
    """
    reasons = []
    words = request.role.lower().replace("-", " ").split()
    if len(words) == 1 and words[0] in ref.GENERIC_ROLES:
        reasons.append(f"The role '{request.role}' is a generic title that covers several different disciplines.")
    if request.location.strip().lower() in ref.UNMAPPABLE_LOCATIONS:
        reasons.append(f"The location '{request.location}' does not map to a single country that Adzuna covers.")
    return reasons


def fallback_questions(request: ScoutRequest, reasons: list[str]) -> list[str]:
    """Template questions used when the LLM could not write its own."""
    questions = []
    if any("generic title" in r for r in reasons):
        questions.append(
            f"Which kind of {request.role.lower()} do you mean (for example software, mechanical, electrical or civil)?"
        )
    if any("single country" in r for r in reasons):
        questions.append("Which country (and city, if any) should the search cover?")
    if not request.seniority:
        questions.append("What seniority level are you hiring for (entry, mid, senior or lead)?")
    return questions[:3] or ["Could you describe the role in a few more words (title and specialism)?"]


def pair_answers(questions: list[str], resume_value: Any) -> list[QA]:
    """Pair the clarifying questions with whatever the caller resumed with.

    `Command(resume=...)` can carry a list (answers in order), a dict
    (question text or 1-based index -> answer) or a single string.
    Unanswered questions are recorded as "(no answer)".
    """
    answers: list[str]
    if isinstance(resume_value, dict):
        answers = []
        for i, question in enumerate(questions, start=1):
            value = resume_value.get(question, resume_value.get(str(i), resume_value.get(i)))
            answers.append(str(value).strip() if value not in (None, "") else "")
    elif isinstance(resume_value, (list, tuple)):
        answers = [str(a).strip() for a in resume_value]
    elif isinstance(resume_value, str):
        parts = [p.strip() for p in resume_value.replace(";", "\n").splitlines() if p.strip()]
        answers = parts if len(parts) == len(questions) else [resume_value.strip()]
    else:
        answers = []
    return [QA(question=q, answer=(answers[i] if i < len(answers) and answers[i] else "(no answer)")) for i, q in enumerate(questions)]


# ===========================================================================
# Planning
# ===========================================================================
def guess_country(location: str) -> str | None:
    """Fallback country lookup ('Austin, Texas' -> 'us'). Checks the most general part first."""
    parts = [p.strip().lower() for p in location.split(",") if p.strip()]
    for part in reversed(parts):
        if part in ref.KNOWN_LOCATIONS:
            return ref.KNOWN_LOCATIONS[part]
    return None


def resolve_currency(request: Request, country: str) -> tuple[str, str | None]:
    """Reporting currency + an optional note.

    The user's currency is used if we have an exchange rate for it; otherwise
    we fall back to the searched country's local currency and say so.
    """
    local = ref.local_currency(country)
    wanted = request.get("currency")
    if not wanted:
        return local, None
    if wanted == local:
        return local, None
    if wanted in ref.FX_PER_USD and local in ref.FX_PER_USD:
        return wanted, (
            f"Pay converted from {local} to {wanted} with static reference rates ({ref.FX_RATES_AS_OF}); "
            "treat converted figures as approximate."
        )
    return local, f"No exchange rate for {wanted}; pay is reported in {local} instead."


def _dedupe_titles(titles: list[str]) -> list[str]:
    seen, out = set(), []
    for title in titles:
        clean = " ".join(str(title).split())[:60]
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def validate_plan_draft(draft: SearchPlanDraft) -> list[str]:
    """Checks on the LLM's plan. Problems are sent back to the model for a retry."""
    problems = []
    if draft.country.lower().strip() not in ref.ADZUNA_COUNTRIES:
        problems.append(
            f"country '{draft.country}' is not an Adzuna country code; use one of {sorted(ref.ADZUNA_COUNTRIES)}"
        )
    if not _dedupe_titles(draft.title_variants):
        problems.append("title_variants must contain at least one job title")
    return problems


def finalise_plan(draft: SearchPlanDraft, request: Request) -> tuple[Plan, list[str]]:
    """Turn a validated LLM draft into the Plan, clamping numbers to safe ranges.

    The user's own role always comes first, at most config.MAX_TITLE_VARIANTS
    variants are kept (one per Adzuna call the run may make), and the date range /
    target count are clamped so a bad model output cannot blow the API quota.
    Returns (plan, notes for the run log).
    """
    notes = []
    country = draft.country.lower().strip()
    all_variants = _dedupe_titles([request["role"], *draft.title_variants])
    variants = all_variants[: config.MAX_TITLE_VARIANTS]
    if len(all_variants) > len(variants):
        dropped = ", ".join(f"'{t}'" for t in all_variants[len(variants):])
        notes.append(
            f"Plan kept the first {len(variants)} titles to fit the Adzuna call budget "
            f"({config.ADZUNA_MAX_CALLS_PER_RUN} calls per run); dropped {dropped}."
        )
    days = max(7, min(int(draft.max_days_old), 60))
    target = max(config.TARGET_COUNT_MIN, min(int(draft.target_count), config.TARGET_COUNT_MAX))
    if days != draft.max_days_old or target != draft.target_count:
        notes.append(f"Plan numbers clamped to safe ranges: max_days_old={days}, target_count={target}.")
    currency, currency_note = resolve_currency(request, country)
    if currency_note:
        notes.append(currency_note)
    plan = Plan(
        title_variants=variants,
        country=country,
        where=draft.where.strip(),
        max_days_old=days,
        target_count=target,
        currency=currency,
        rationale=draft.rationale.strip(),
    )
    return plan, notes


def fallback_plan(request: Request) -> tuple[Plan | None, list[str]]:
    """Deterministic plan used when the LLM planner fails. None if no country found."""
    country = guess_country(request["location"])
    if country is None:
        return None, [f"Could not map the location '{request['location']}' to an Adzuna country."]
    currency, currency_note = resolve_currency(request, country)
    plan = Plan(
        title_variants=[request["role"]],
        country=country,
        where=request["location"],
        max_days_old=config.DEFAULT_MAX_DAYS_OLD,
        target_count=config.DEFAULT_TARGET_COUNT,
        currency=currency,
        rationale="Fallback plan (LLM planner unavailable): the role as given, last 30 days.",
    )
    return plan, ["Used the rule-based fallback search plan."] + ([currency_note] if currency_note else [])


# ===========================================================================
# Plan review (the second pause): apply the user's decision
# ===========================================================================
_APPROVE_WORDS = {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "fine", "looks good"}


def _titles_from(value: Any) -> list[str]:
    """Titles from a list, or from text separated by ';' or new lines."""
    if isinstance(value, str):
        value = value.replace("\n", ";").split(";")
    return _dedupe_titles([str(t) for t in (value or [])])


def apply_plan_review(plan: Plan, decision: Any) -> tuple[Plan, str]:
    """Apply what the user answered at the plan-review pause. Returns (plan, run note).

    `Command(resume=...)` may carry:
    - nothing, True, or an approval word ("approve", "yes", "") -> plan unchanged;
    - a dict with any of `title_variants` (list, or text split on ';'),
      `where` (text; "" = whole country) and `max_days_old` -> those fields changed;
    - any other text -> taken as the new list of titles.
    Edits get the same limits as the model's plan: at most MAX_TITLE_VARIANTS
    titles (one Adzuna call each) and a date range of 7-60 days. An edit that
    would leave no titles keeps the planned ones.
    """
    if decision is None or decision is True or (isinstance(decision, str) and decision.strip().lower() in _APPROVE_WORDS):
        return Plan(**plan), "Search plan approved by the user without changes."
    if isinstance(decision, dict) and str(decision.get("action", "")).lower() == "approve" and len(decision) == 1:
        return Plan(**plan), "Search plan approved by the user without changes."
    edits = decision if isinstance(decision, dict) else {"title_variants": decision}

    new, changes = Plan(**plan), []
    if "title_variants" in edits:
        titles = _titles_from(edits["title_variants"])
        too_many = len(titles) > config.MAX_TITLE_VARIANTS
        titles = titles[: config.MAX_TITLE_VARIANTS]
        if titles and [t.lower() for t in titles] != [t.lower() for t in plan["title_variants"]]:
            new["title_variants"] = titles
            changes.append(
                f"titles {titles} (planned: {plan['title_variants']})"
                + (f", only the first {config.MAX_TITLE_VARIANTS} kept because each costs one Adzuna call" if too_many else "")
            )
    if "where" in edits and edits["where"] is not None:
        where = " ".join(str(edits["where"]).split())
        if where.lower() != plan["where"].lower():
            new["where"] = where
            changes.append(f"location '{where or 'whole country'}' (planned: '{plan['where'] or 'whole country'}')")
    if edits.get("max_days_old") not in (None, ""):
        try:
            days = max(7, min(int(edits["max_days_old"]), 60))
        except (TypeError, ValueError):
            days = plan["max_days_old"]
        if days != plan["max_days_old"]:
            new["max_days_old"] = days
            changes.append(f"last {days} days (planned: {plan['max_days_old']})")
    if not changes:
        return new, "Search plan approved by the user without changes."
    return new, "Search plan edited by the user before any search: " + "; ".join(changes) + "."


# ===========================================================================
# Fetching: sanitising the model's tool calls
# ===========================================================================
def query_key(title: str, where: str, country: str, max_days_old: int) -> tuple[str, str, str, int]:
    return (title.strip().lower(), where.strip().lower(), country.strip().lower(), int(max_days_old))


def results_per_query(plan: Plan) -> int:
    """Split the target count across title variants (10-100 per query)."""
    per = math.ceil(plan["target_count"] / max(1, len(plan["title_variants"])))
    return max(10, min(per, 100))


def sanitize_tool_calls(calls: list[dict[str, Any]], plan: Plan, already_run: list[QueryLog]) -> list[dict[str, Any]]:
    """Validate the model's proposed `search_jobs` calls against the plan.

    The model chooses the titles and result counts; the plan fixes country,
    location and date range (so the model cannot drift away from the request).
    Repeated queries and calls beyond the per-fetch limit are dropped.
    """
    done = {query_key(q["title"], q["where"], q["country"], q["max_days_old"]) for q in already_run}
    allowed_titles = {t.lower() for t in plan["title_variants"]}
    clean: list[dict[str, Any]] = []
    for call in calls:
        if call.get("name") != "search_jobs":
            continue
        args = call.get("args") or {}
        title = " ".join(str(args.get("title", "")).split())
        if not title or title.lower() not in allowed_titles:
            continue  # only titles from the validated plan
        try:
            max_results = int(args.get("max_results", results_per_query(plan)))
        except (TypeError, ValueError):
            max_results = results_per_query(plan)
        fixed = {
            "title": title,
            "country": plan["country"],
            "where": plan["where"],
            "max_days_old": plan["max_days_old"],
            "max_results": max(10, min(max_results, 100)),
        }
        key = query_key(fixed["title"], fixed["where"], fixed["country"], fixed["max_days_old"])
        if key in done:
            continue
        done.add(key)
        clean.append(fixed)
    return clean[: config.MAX_TOOL_CALLS_PER_FETCH]


def default_tool_calls(plan: Plan, already_run: list[QueryLog]) -> list[dict[str, Any]]:
    """One call per title variant not searched yet (fallback when the model proposes none)."""
    proposed = [{"name": "search_jobs", "args": {"title": t, "max_results": results_per_query(plan)}} for t in plan["title_variants"]]
    return sanitize_tool_calls(proposed, plan, already_run)


# ===========================================================================
# Broadening
# ===========================================================================
def broaden_plan(plan: Plan, attempt: int, extra_titles: list[str]) -> tuple[Plan, str]:
    """Make the search wider. Attempt 1 widens the date range and adds titles;
    attempt 2 also searches the whole country instead of one city/region.

    Returns (new plan, note describing what changed).
    """
    changes = []
    new = Plan(**plan)
    # Same limit as the plan: more titles than calls would only mean skipped searches.
    titles = _dedupe_titles([*plan["title_variants"], *extra_titles])[: config.MAX_TITLE_VARIANTS]
    added = titles[len(plan["title_variants"]):]
    if added:
        new["title_variants"] = titles
        changes.append("added titles " + ", ".join(f"'{t}'" for t in added))
    days = min(plan["max_days_old"] * 2, config.MAX_DAYS_OLD_CAP)
    if days != plan["max_days_old"]:
        new["max_days_old"] = days
        changes.append(f"widened the date range to {days} days")
    if attempt >= 2 and plan["where"]:
        new["where"] = ""
        country_name = ref.ADZUNA_COUNTRIES.get(plan["country"], (plan["country"],))[0]
        changes.append(f"searched all of {country_name} instead of '{plan['where']}'")
    if not changes:
        changes.append("no wider search was possible")
    return new, f"Broadening attempt {attempt}: " + "; ".join(changes) + "."
