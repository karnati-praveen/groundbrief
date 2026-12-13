"""Graph nodes. Each node takes the state and returns a partial state update.

Flow (see graph.py):
  intake -> [ambiguous?] -> clarify (interrupt) -> plan -> [review?] -> review_plan (interrupt) -> fetch
         -> [too few?] -> broaden -> fetch ...
         -> extract_skills x N (parallel, Send) -> analyse -> brief

Error-handling rule used everywhere: an LLM failure (LLMError) never crashes
the run. The node falls back to a deterministic rule and records a warning in
the run notes. Only a rejected key, model or endpoint (LLMAuthError, not
a subclass of LLMError) stops the run, at intake, before any Adzuna call.

Dependencies (LLM client, search tool, clock) are injected through the
constructor, so tests run the whole graph with fakes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.config import get_config, get_store
from langgraph.types import interrupt
from pydantic import ValidationError

from . import config, prompts
from .analysis import (
    BatchAggregate,
    aggregate_batch,
    chunk,
    dedupe_postings,
    finalise_metrics,
    ground_skills,
    lexicon_skills,
    market_size,
    parse_created,
    posting_text,
)
from .brief import (
    allowed_numbers_for,
    assemble_brief,
    build_insights,
    count_range,
    facts_prompt,
    drop_flagged_sentences,
    fallback_judgement,
    majority_outlook,
    render_markdown,
    title_candidates,
    validate_judgement,
)
from .llm import LLMClient, LLMError
from .memory import REMEMBERED_FIELDS, load_preferences, save_preferences
from .planning import (
    apply_plan_review,
    broaden_plan,
    default_tool_calls,
    fallback_plan,
    fallback_questions,
    finalise_plan,
    heuristic_ambiguity,
    pair_answers,
    results_per_query,
    sanitize_tool_calls,
    validate_plan_draft,
)
from .schemas import (
    AmbiguityCheck,
    BriefJudgement,
    BroadenSuggestion,
    ClaimCheck,
    MarketMetrics,
    RefinedRequest,
    ScoutRequest,
    SearchPlanDraft,
    SkillExtraction,
    UnsupportedClaim,
)
from .state import QueryLog, ScoutState, SkillChunkResult, SkillTask

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _current_store():
    """The Store the graph was compiled with (None outside a run, e.g. in a unit test)."""
    try:
        return get_store()
    except Exception:  # noqa: BLE001 - no runtime context
        return None


def _current_user_id() -> str | None:
    """`user_id` from the run's config ({"configurable": {"user_id": ...}}); None = the default user."""
    try:
        return (get_config().get("configurable") or {}).get("user_id")
    except Exception:  # noqa: BLE001 - no runtime context
        return None


def _validate_ambiguity(check: AmbiguityCheck) -> list[str]:
    if check.is_ambiguous and not 1 <= len([q for q in check.questions if q.strip()]) <= 3:
        return ["when is_ambiguous is true, give 1 to 3 non-empty questions"]
    return []


def _skills_validator(ids: set[str]) -> Callable[[SkillExtraction], list[str]]:
    """Reject an extraction whose posting_ids match none of the postings we sent."""
    def validate(out: SkillExtraction) -> list[str]:
        if ids and not any(item.posting_id in ids for item in out.items):
            return ["none of the returned posting_id values match the postings given; copy the ids exactly"]
        return []
    return validate


class ScoutNodes:
    def __init__(self, llm: LLMClient, search_tool: BaseTool, *, now: Callable[[], datetime] = utc_now):
        self.llm = llm
        self.search_tool = search_tool
        self.now = now

    # ------------------------------------------------------------------ 1
    def intake(self, state: ScoutState) -> dict[str, Any]:
        """Validate the request and decide whether it is ambiguous.

        Ambiguous = rule-based check OR the LLM's judgement says so. The
        clarifying questions are written HERE (not in `clarify`) because
        LangGraph re-runs the interrupted node from the top when resuming;
        keeping LLM work out of `clarify` means it is not repeated.
        """
        request = ScoutRequest.model_validate(state["request"])
        request, notes, warnings = self._apply_preferences(request, remember=bool(state.get("remember_preferences")))
        rule_reasons = heuristic_ambiguity(request)
        try:
            check = self.llm.structured(
                AmbiguityCheck,
                system=prompts.AMBIGUITY_SYSTEM,
                user=prompts.ambiguity_user(request.model_dump()),
                validate=_validate_ambiguity,
            )
        except LLMError as exc:
            warnings.append(f"LLM ambiguity check failed, used rule-based check only: {exc}")
            check = AmbiguityCheck(is_ambiguous=False)

        is_ambiguous = bool(rule_reasons) or check.is_ambiguous
        reasons = rule_reasons + [r for r in check.reasons if r not in rule_reasons]
        questions = [q.strip() for q in check.questions if q.strip()][:3]
        if is_ambiguous and not questions:
            questions = fallback_questions(request, rule_reasons)

        logger.info("Intake: %s, %s -> %s", request.role, request.location, "ambiguous" if is_ambiguous else "clear")
        return {
            "request": request.model_dump(),
            "ambiguity": {"is_ambiguous": is_ambiguous, "reasons": reasons if is_ambiguous else [], "questions": questions if is_ambiguous else []},
            "clarifications": [],
            "postings": [],
            "duplicates_removed": 0,
            "broaden_attempts": 0,
            "fatal_error": None,
            "adzuna_budget_spent": False,
            "adzuna_api_calls": 0,
            "adzuna_cache_hits": 0,
            "notes": notes,
            "warnings": warnings,
        }

    def _apply_preferences(self, request: ScoutRequest, *, remember: bool) -> tuple[ScoutRequest, list[str], list[str]]:
        """Long-term memory (LangGraph Store, see memory.py).

        Fields the user did not give (currency, pay period) come from their saved
        defaults; a field the user gave always wins. With `remember`, the fields
        given in this request are saved as the new defaults for later runs.
        Returns (request with every field resolved, notes, warnings).
        """
        store, user_id = _current_store(), _current_user_id()
        given = {f: getattr(request, f) for f in REMEMBERED_FIELDS if getattr(request, f) is not None}
        notes: list[str] = []
        warnings: list[str] = []
        saved = load_preferences(store, user_id)
        used = {f: saved[f] for f in REMEMBERED_FIELDS if f not in given and saved.get(f)}
        try:
            resolved = ScoutRequest.model_validate({**request.model_dump(), **used})
        except ValidationError:
            warnings.append(f"Ignored saved defaults that are not valid: {used}.")
            resolved, used = request, {}
        if used:
            notes.append(
                "Used your saved defaults from an earlier run (long-term memory): "
                + ", ".join(f"{k} {v}" for k, v in used.items()) + ". Give a value in the request to override it."
            )
        if remember and given and store is not None:
            save_preferences(store, user_id, given)
            notes.append("Saved as your defaults for future runs: " + ", ".join(f"{k} {v}" for k, v in given.items()) + ".")
        if resolved.period is None:
            resolved = resolved.model_copy(update={"period": "annual"})  # the default when nothing is given or saved
        return resolved, notes, warnings

    # ------------------------------------------------------------------ 2
    def clarify(self, state: ScoutState) -> dict[str, Any]:
        """Pause the graph and ask the user. Resumed with Command(resume=answers).

        `interrupt()` saves a checkpoint (MemorySaver) and returns control to the
        caller. When the caller invokes the graph again on the same thread_id
        with Command(resume=...), this node runs again and `interrupt()` returns
        the resume value instead of pausing.
        """
        ambiguity = state["ambiguity"]
        resume_value = interrupt(
            {
                "kind": "clarification",
                "questions": ambiguity["questions"],
                "reasons": ambiguity["reasons"],
                "request": state["request"],
            }
        )
        qa = pair_answers(ambiguity["questions"], resume_value)
        request = dict(state["request"])
        notes, warnings = [], []
        try:  # LLM extraction: fold free-text answers into a sharper role/location
            refined = self.llm.structured(
                RefinedRequest, system=prompts.REFINE_SYSTEM, user=prompts.refine_user(request, list(qa))
            )
            updated = ScoutRequest.model_validate(
                {**request, "role": refined.role, "location": refined.location, "seniority": refined.seniority or request.get("seniority")}
            ).model_dump()
            if (updated["role"], updated["location"]) != (request["role"], request["location"]):
                notes.append(
                    f"Request refined from '{request['role']}, {request['location']}' to "
                    f"'{updated['role']}, {updated['location']}' using the clarification answers."
                )
            request = updated
        except (LLMError, ValidationError) as exc:
            warnings.append(f"Could not refine the request from the answers ({type(exc).__name__}); the planner uses the raw answers.")
        return {"clarifications": qa, "request": request, "notes": notes, "warnings": warnings}

    # ------------------------------------------------------------------ 3
    def plan(self, state: ScoutState) -> dict[str, Any]:
        """LLM proposes title variants, country, location, date range, target count; Python validates and clamps."""
        request = state["request"]
        qa = list(state.get("clarifications", []))
        warnings: list[str] = []
        try:
            draft = self.llm.structured(
                SearchPlanDraft,
                system=prompts.PLAN_SYSTEM,
                user=prompts.plan_user(dict(request), qa),
                validate=validate_plan_draft,
            )
            plan, notes = finalise_plan(draft, request)
        except LLMError as exc:
            warnings.append(f"LLM planner failed: {exc}")
            plan, notes = fallback_plan(request)
            if plan is None:
                return {"fatal_error": notes[0], "warnings": warnings + notes}

        notes.insert(
            0,
            f"Search plan: titles {plan['title_variants']} in '{plan['where'] or 'whole country'}' "
            f"({plan['country']}), last {plan['max_days_old']} days, target {plan['target_count']} postings. {plan['rationale']}",
        )
        logger.info("Plan: %s", notes[0])
        return {"plan": plan, "notes": notes, "warnings": warnings}

    # ------------------------------------------------------------------ 3b
    def review_plan(self, state: ScoutState) -> dict[str, Any]:
        """Second pause (optional): show the plan BEFORE any Adzuna call; the user approves or edits it.

        Runs only when the caller set `review_plan` (graph.route_after_plan). Like
        `clarify`, it is re-run from the top on resume, so it does no LLM work:
        the plan is already in the state. Resumed with Command(resume=decision),
        see planning.apply_plan_review for the accepted shapes.
        """
        plan = state["plan"]
        decision = interrupt(
            {
                "kind": "plan_review",
                "plan": plan,
                "request": state["request"],
                "max_calls": config.ADZUNA_MAX_CALLS_PER_RUN,   # each title costs up to one Adzuna call
                "max_titles": config.MAX_TITLE_VARIANTS,
            }
        )
        new_plan, note = apply_plan_review(plan, decision)
        logger.info(note)
        update: dict[str, Any] = {"plan": new_plan, "plan_review": note}  # shown in the run notes' "Search plan review" line
        if new_plan != plan:  # the assumptions list already holds the proposed plan; add the one that runs
            update["notes"] = [
                f"Search plan as run, after the user's edit: titles {new_plan['title_variants']} in "
                f"'{new_plan['where'] or 'whole country'}' ({new_plan['country']}), last {new_plan['max_days_old']} days."
            ]
        return update

    # ------------------------------------------------------------------ 4
    def fetch(self, state: ScoutState) -> dict[str, Any]:
        """The model (tool-bound) proposes search_jobs calls; we validate and run them, then dedupe."""
        if state.get("fatal_error") or not state.get("plan"):
            return {}
        plan = state["plan"]
        already_run: list[QueryLog] = list(state.get("queries_run", []))
        notes, warnings = [], []
        try:
            proposed = self.llm.tool_calls(
                [self.search_tool],
                system=prompts.FETCH_SYSTEM,
                user=prompts.fetch_user(dict(plan), list(already_run), results_per_query(plan)),
            )
            calls = sanitize_tool_calls(proposed, plan, already_run)
            if not calls:
                calls = default_tool_calls(plan, already_run)
                if calls:
                    notes.append("The model proposed no new valid searches; ran one search per planned title instead.")
        except LLMError as exc:
            warnings.append(f"LLM tool-calling failed, ran one search per planned title: {exc}")
            calls = default_tool_calls(plan, already_run)

        new_postings, logs = [], []
        fatal_error = None
        api_calls = cache_hits = 0
        budget_notes: list[str] = []      # searches skipped or cut short by the call budget
        calls_left = None                 # calls the run may still make (None = unlimited/unknown)
        for args in calls:
            # Searches keep running after the budget is spent: the client refuses any
            # page that would need a real request, but pages already cached are free.
            logger.info("search_jobs(%s)", args)
            result = self.search_tool.invoke(args)  # the tool never raises; errors come back as data
            found = result.get("postings", [])
            new_postings.extend(found)
            api_calls += result.get("api_calls", 0)
            cache_hits += result.get("cache_hits", 0)
            if result.get("calls_left") is not None:
                calls_left = result["calls_left"]
            error = "; ".join(result.get("errors", [])) or None
            if error:
                warnings.append(f"Search '{args['title']}' failed: {error}")
            if result.get("budget_exhausted"):
                budget_notes.append(result.get("budget_note") or "call budget spent")
                status = "stopped early: call budget spent" if found else "not run: call budget spent"
                error = f"{error}; {status}" if error else status
            logs.append(
                QueryLog(title=args["title"], where=args["where"], country=args["country"],
                         max_days_old=args["max_days_old"], returned=len(found),
                         total_available=result.get("total_available"), error=error,
                         api_calls=result.get("api_calls", 0), cache_hits=result.get("cache_hits", 0))
            )
            if result.get("fatal"):
                fatal_error = error
                break  # e.g. bad credentials: every further call would fail the same way

        merged, removed = dedupe_postings([*state.get("postings", []), *new_postings])
        logger.info("Fetched %d postings (%d duplicates removed); %d unique so far", len(new_postings), removed, len(merged))

        # The budget counts as spent when a page we needed was refused, or when this
        # run's real calls have used up everything it may make. In cache-only mode no
        # real call is ever made, so only a refusal stops it: broadened searches can
        # still be answered from the cache.
        run_api_calls = state.get("adzuna_api_calls", 0) + api_calls
        budget_spent = bool(state.get("adzuna_budget_spent")) or bool(budget_notes) or (calls_left == 0 and run_api_calls > 0)
        if budget_notes:
            warnings.append(
                f"Adzuna call budget reached ({budget_notes[0]}): {len(budget_notes)} of {len(calls)} searches "
                f"were skipped or cut short; analysing the {len(merged)} unique postings already fetched."
            )
        elif budget_spent and not state.get("adzuna_budget_spent"):
            warnings.append(
                f"The Adzuna call budget is used up ({run_api_calls} call(s) this run); no further searches will be made."
            )
        if budget_spent and not state.get("adzuna_budget_spent") and len(merged) < config.MIN_POSTINGS:
            warnings.append(
                f"Not broadening the search: the Adzuna call budget for this run is spent "
                f"(limit {config.ADZUNA_MAX_CALLS_PER_RUN} calls per run, ADZUNA_MAX_CALLS_PER_RUN)."
            )

        update: dict[str, Any] = {
            "postings": merged,
            "queries_run": logs,
            "duplicates_removed": state.get("duplicates_removed", 0) + removed,
            "adzuna_api_calls": run_api_calls,
            "adzuna_cache_hits": state.get("adzuna_cache_hits", 0) + cache_hits,
            "adzuna_budget_spent": budget_spent,
            "notes": notes,
            "warnings": warnings,
        }
        if fatal_error:
            update["fatal_error"] = fatal_error
        return update

    # ------------------------------------------------------------------ 5
    def broaden(self, state: ScoutState) -> dict[str, Any]:
        """Widen the plan: LLM suggests substitute titles (judgement); Python widens dates/location."""
        attempt = state.get("broaden_attempts", 0) + 1
        plan = state["plan"]
        extra: list[str] = []
        warnings: list[str] = []
        try:
            suggestion = self.llm.structured(
                BroadenSuggestion,
                system=prompts.BROADEN_SYSTEM,
                user=prompts.broaden_user(
                    dict(state["request"]), dict(plan), len(state.get("postings", [])), config.MIN_POSTINGS,
                    list(state.get("queries_run", [])),  # the tool's results, so the model reacts to them
                ),
            )
            extra = suggestion.extra_title_variants[:3]
        except LLMError as exc:
            warnings.append(f"LLM broadening suggestion failed; widened dates/location only: {exc}")
        new_plan, note = broaden_plan(plan, attempt, extra)
        logger.info(note)
        return {"plan": new_plan, "broaden_attempts": attempt, "notes": [note], "warnings": warnings}

    # ------------------------------------------------------------------ 6a
    def extract_skills(self, task: SkillTask) -> dict[str, Any]:
        """Map step: skills for ONE chunk of postings (at most LLM_EXTRACTION_CHUNK).

        graph.fan_out_after_fetch starts one of these per chunk with Send(), and
        LangGraph runs them in parallel; `skill_results` has an add-reducer, so
        every branch's result is kept, then `analyse` merges them. The model
        extracts; Python keeps only skills that appear in the posting text. If the
        model fails for this chunk, a keyword scan is used for this chunk only.
        """
        part = task["chunk_postings"]
        ids = {p["id"] for p in part}
        skills: dict[str, list[str]] = {}
        sources: dict[str, str] = {}
        dropped_total = 0
        warnings: list[str] = []
        try:
            out = self.llm.structured(
                SkillExtraction,
                system=prompts.SKILLS_SYSTEM,
                user=prompts.skills_user(part),
                validate=_skills_validator(ids),
            )
            by_id = {item.posting_id: item.skills for item in out.items if item.posting_id in ids}
            for p in part:
                kept, dropped = ground_skills(by_id.get(p["id"], []), posting_text(p))
                skills[p["id"]], sources[p["id"]] = kept, "llm"
                dropped_total += dropped
        except LLMError as exc:
            warnings.append(f"Skill extraction by the model failed for {len(part)} postings; used keyword matching: {exc}")
            for p in part:
                skills[p["id"]], sources[p["id"]] = lexicon_skills(posting_text(p)), "lexicon"
        result = SkillChunkResult(chunk_index=task["chunk_index"], skills=skills, sources=sources, ungrounded_dropped=dropped_total)
        return {"skill_results": [result], "warnings": warnings}

    # ------------------------------------------------------------------ 6b
    def analyse(self, state: ScoutState) -> dict[str, Any]:
        """Reduce step: merge the parallel skill results and compute every metric in Python.

        The Python aggregation itself runs in batches of 100 when there are more
        than 200 postings (map-reduce over BatchAggregate; merging is exact).
        """
        postings = list(state.get("postings", []))
        request = state["request"]
        plan = state.get("plan") or {}
        currency = plan.get("currency") or request.get("currency") or "USD"
        notes, warnings = [], []
        # "As of" = when the data was fetched. For cached pages that is the original
        # fetch time, not today, so a demo on cached data reports the same figures.
        fetch_times = sorted(t for t in (parse_created(p.get("fetched_at")) for p in postings) if t)
        as_of = fetch_times[-1] if fetch_times else self.now()
        if state.get("adzuna_cache_hits"):
            span = fetch_times[0].date().isoformat() if fetch_times else "an earlier run"
            if fetch_times and fetch_times[0].date() != fetch_times[-1].date():
                span += f" to {fetch_times[-1].date().isoformat()}"
            notes.append(
                f"{state['adzuna_cache_hits']} Adzuna result page(s) came from the local cache (fetched {span}); "
                "recency is measured from when each page was fetched."
            )

        # Merge the parallel extract_skills results (one per chunk, see fan_out_after_fetch).
        results = sorted(state.get("skill_results", []), key=lambda r: r["chunk_index"])
        skills: dict[str, list[str]] = {}
        sources: dict[str, str] = {}
        for r in results:
            skills.update(r["skills"])
            sources.update(r["sources"])
        if len(results) > 1:
            notes.append(
                f"Skills were extracted from {len(postings)} postings in {len(results)} chunks of up to "
                f"{config.LLM_EXTRACTION_CHUNK}, run in parallel (LangGraph Send); no prompt held more than "
                f"{config.LLM_EXTRACTION_CHUNK} postings."
            )

        batches = chunk(postings, config.BATCH_SIZE) if len(postings) > config.BATCH_THRESHOLD else [postings]
        if len(batches) > 1:
            notes.append(f"{len(postings)} postings analysed in {len(batches)} batches of up to {config.BATCH_SIZE}; batch results merged exactly.")

        total = BatchAggregate(ungrounded_dropped=sum(r["ungrounded_dropped"] for r in results))
        for batch in batches:
            if batch:
                total = total.merge(aggregate_batch(batch, skills, currency, as_of, skill_sources=sources))
        metrics = finalise_metrics(total, currency=currency, period=request["period"], as_of=as_of, batches=len(batches) if postings else 0)
        if plan:  # open-market size from Adzuna's counts (the sample above is only the newest postings)
            lo, hi, complete, title_counts = market_size(
                state.get("queries_run", []), country=plan["country"], where=plan["where"], max_days_old=plan["max_days_old"]
            )
            metrics.demand.market_total_min, metrics.demand.market_total_max = lo, hi
            metrics.demand.sample_complete = complete
            metrics.searched_title_counts = title_counts
            if not complete:
                notes.append(
                    f"Adzuna lists {count_range(lo, hi)} matching postings; only the newest were fetched, so pay, "
                    "skills and employer figures describe a recent sample, and recency describes the sample, not the market."
                )

        # Run notes that explain how the numbers were produced.
        pay = metrics.pay
        notes.append("Pay figures use only employer-disclosed salaries; a salary range counts as its midpoint.")
        if pay.predicted_excluded:
            notes.append(f"{pay.predicted_excluded} postings with Adzuna-estimated (not disclosed) salaries were excluded from pay figures.")
        if pay.period_conversions:
            conv = ", ".join(f"{n} {period}" for period, n in sorted(pay.period_conversions.items()))
            notes.append(f"Converted to annual before analysis: {conv} (hourly x2080, daily x260, weekly x52, monthly x12).")
        if pay.outliers_excluded:
            notes.append(f"{pay.outliers_excluded} implausible salary values were excluded as outliers.")
        if metrics.skills.ungrounded_dropped:
            notes.append(f"{metrics.skills.ungrounded_dropped} model-extracted skills were dropped because they do not appear in the posting text.")
        notes.append("Skills come from Adzuna's description snippets (not full ads), so skill counts are lower bounds.")
        notes.append("Broad terms such as 'AI', 'Automation' or 'Data Analytics' and industry names are not counted as skills.")
        if len(postings) < config.MIN_POSTINGS:
            warnings.append(
                f"Only {len(postings)} unique postings after {state.get('broaden_attempts', 0)} broadening attempt(s); "
                "treat the figures as indicative."
            )
        return {"metrics": metrics.model_dump(mode="json"), "notes": notes, "warnings": warnings}

    # ------------------------------------------------------------------ 7
    def brief(self, state: ScoutState) -> dict[str, Any]:
        """Python builds the statements; the LLM adds judgement; Pydantic assembles the brief."""
        metrics = MarketMetrics.model_validate(state["metrics"])
        request = state["request"]
        plan = state.get("plan") or {}
        insights = build_insights(
            metrics, role=request["role"], location=request["location"], days=plan.get("max_days_old", config.DEFAULT_MAX_DAYS_OLD)
        )
        notes: list[str] = []
        warnings: list[str] = []
        judgement: BriefJudgement | None = None
        votes: tuple[int, int] | None = None
        if metrics.demand.total_postings:
            candidates = title_candidates(metrics, plan.get("title_variants", [request["role"]]), request.get("seniority"))
            user = facts_prompt(metrics, insights, candidates, dict(request))
            allowed = allowed_numbers_for(user)
            ids = {i.id for i in insights} | {"seniority_mix"}

            def validate(j: BriefJudgement) -> list[str]:
                return validate_judgement(j, allowed_numbers=allowed, insight_ids=ids, candidates=candidates)

            draws, errors = self._draw_judgements(user, validate, config.JUDGEMENT_VOTES)
            if draws:
                judgement, votes_for = majority_outlook(draws)
                votes = (votes_for, len(draws))
                if len(draws) > 1:
                    tally = ", ".join(f"{label} {n}" for label, n in Counter(d.outlook_label for d in draws).most_common())
                    notes.append(
                        f"The judgement (summary, title, outlook) was drawn {len(draws)} times independently; "
                        f"the hiring outlook is the majority label ({tally})."
                    )
                if errors:
                    warnings.append(f"{len(errors)} of {config.JUDGEMENT_VOTES} judgement draws failed and were not counted: {errors[0]}")
                judgement = self._check_claims(judgement, user, validate, notes, warnings)
            else:
                warnings.append(f"LLM judgement failed; brief uses rule-based summary and a default outlook: {errors[0]}")
                judgement = fallback_judgement(insights, candidates, request["role"])

        brief = assemble_brief(
            state={**state, "notes": [*state.get("notes", []), *notes], "warnings": [*state.get("warnings", []), *warnings]},
            metrics=metrics,
            insights=insights,
            judgement=judgement,
            model_name=self.llm.model_name,
            generated_at=self.now().strftime("%Y-%m-%d %H:%M UTC"),
            outlook_votes=votes,
        )
        return {"brief": brief.model_dump(mode="json"), "brief_markdown": render_markdown(brief), "notes": notes, "warnings": warnings}

    def _draw_judgements(self, user: str, validate: Callable, n: int) -> tuple[list[BriefJudgement], list[str]]:
        """n independent judgement draws, run at the same time (self-consistency).

        Even at temperature 0 the model can label the same facts differently from run
        to run; a majority over draws is steadier than any single draw. LLMError ->
        that draw is not counted; LLMAuthError is not caught and stops the run.
        """
        def draw() -> BriefJudgement:
            return self.llm.structured(BriefJudgement, system=prompts.BRIEF_SYSTEM, user=user, validate=validate)

        draws, errors = [], []
        with ThreadPoolExecutor(max_workers=max(1, n)) as pool:
            futures = [pool.submit(draw) for _ in range(max(1, n))]
            for future in futures:
                try:
                    draws.append(future.result())
                except LLMError as exc:
                    errors.append(str(exc))
        return draws, errors

    def _unsupported_claims(self, facts: str, judgement: BriefJudgement) -> list[UnsupportedClaim] | None:
        """Second model pass: claims in the draft that FACTS do not support (None = check unavailable).

        The validator makes the checker quote the draft exactly, so it cannot flag
        words the draft never used.
        """
        draft = " ".join([judgement.summary, judgement.title_rationale, judgement.outlook_reason,
                          *[i.implication for i in judgement.implications]])
        def squash(text: str) -> str:
            return " ".join(text.lower().split()).strip(" .\"'")

        def quoted_exactly(check: ClaimCheck) -> list[str]:
            return [f'"{c.text}" does not appear in the draft; quote the draft exactly'
                    for c in check.unsupported if squash(c.text) not in squash(draft)]

        try:
            return self.llm.structured(
                ClaimCheck, system=prompts.CLAIM_CHECK_SYSTEM, user=prompts.claim_check_user(facts, judgement), validate=quoted_exactly
            ).unsupported
        except LLMError as exc:
            logger.warning("Claim check unavailable: %s", exc)
            return None

    def _check_claims(self, judgement: BriefJudgement, facts: str, validate: Callable,
                      notes: list[str], warnings: list[str]) -> BriefJudgement:
        """Check the voted judgement's claims against FACTS; rewrite once if any are unsupported.

        The figures are already checked in code (validate_judgement); this catches what
        code cannot, such as a comparison with a benchmark that is not in FACTS.
        """
        found = self._unsupported_claims(facts, judgement)
        if found is None:
            warnings.append("The claim check (a second model pass over the judgement) was unavailable; only its figures were checked.")
            return judgement
        if not found:
            notes.append("A second model pass checked each claim in the judgement against FACTS and found none unsupported.")
            return judgement
        flagged = "; ".join(f'"{c.text}" ({c.reason})' for c in found)
        label = judgement.outlook_label

        def keep_label(j: BriefJudgement) -> list[str]:
            return validate(j) + ([] if j.outlook_label == label else [f'outlook_label must stay "{label}", the voted label'])

        try:
            revised = self.llm.structured(
                BriefJudgement, system=prompts.BRIEF_SYSTEM, user=prompts.revise_user(facts, found, label), validate=keep_label
            )
            remaining = self._unsupported_claims(facts, revised)
        except LLMError as exc:
            notes.append(f"A second model pass found claims not supported by FACTS: {flagged}. The rewrite failed ({exc}).")
            best, left = judgement, found
        else:
            if remaining is None:
                notes.append(f"A second model pass found claims not supported by FACTS: {flagged}. The judgement was rewritten without them.")
                warnings.append("The rewritten judgement could not be re-checked (claim check unavailable).")
                return revised
            if len(remaining) > len(found):
                notes.append(f"A second model pass found claims not supported by FACTS: {flagged}. "
                             "The rewrite was flagged more often, so the first draft was kept.")
                best, left = judgement, found
            else:
                notes.append(f"A second model pass found claims not supported by FACTS: {flagged}. The judgement was rewritten without them.")
                best, left = revised, remaining
        if left:  # still flagged: cut those sentences rather than spend more calls
            best, removed, kept = drop_flagged_sentences(best, left)
            if removed:
                notes.append("Removed because the check still flagged them: " + " | ".join(f'"{r}"' for r in removed))
            if kept:
                warnings.append("Still flagged after one rewrite: " + "; ".join(f'"{c.text}" ({c.reason})' for c in kept))
        return best
