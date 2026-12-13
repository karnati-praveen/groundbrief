"""Command-line entry point.

Examples:
  python -m scout --role "Data Analyst" --location "Bangalore"
  python -m scout --role "Engineer" --location "Texas"              # pauses and asks questions
  python -m scout --role "Engineer" --location "Texas" --answers-file samples/engineer_texas_answers.json
  python -m scout --role "Data Analyst" --location "Bangalore" --cache-only   # no Adzuna calls at all
  python -m scout --role "Data Analyst" --location "Bangalore" --review-plan  # approve/edit the plan first

How the pause works: the graph runs until `interrupt()` in the clarify node.
The CLI shows the questions, collects answers (prompt, --answer or
--answers-file) and calls the graph again with Command(resume=answers) on the
SAME thread_id, so MemorySaver restores the paused run and it continues.

Adzuna usage: every result page is cached in .cache/adzuna/responses/, each run
may make at most config.ADZUNA_MAX_CALLS_PER_RUN real calls, and the all-time
count is kept in .cache/adzuna/usage.json (see adzuna_usage.py). The CLI prints
each real call as it happens and a summary at the end.

Exit codes: 0 success, 1 run failed, 2 bad input or missing keys,
3 answers needed but no terminal to ask them on.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.types import Command
from pydantic import ValidationError

from . import config
from .adzuna_usage import CallTracker, ResponseCache
from .config import ConfigError, Settings
from .graph import build_graph
from .llm import LLMAuthError, build_llm
from .memory import DEFAULT_USER, PreferenceStore, forget_preferences, load_preferences
from .schemas import ScoutRequest
from .tools import AdzunaClient, make_search_jobs_tool

logger = logging.getLogger("scout")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scout", description="Groundbrief, a talent-market scout agent: a hiring brief from live job postings.")
    parser.add_argument("--role", required=True, help='Role to research, e.g. "Data Analyst"')
    parser.add_argument("--location", required=True, help='Location, e.g. "Bangalore" or "Texas"')
    parser.add_argument("--seniority", help="Optional seniority, e.g. junior, mid, senior, lead")
    parser.add_argument("--work-mode", default="any", choices=["remote", "onsite", "hybrid", "any"])
    parser.add_argument("--currency", help="3-letter currency for pay figures (default: local currency of the country)")
    parser.add_argument(
        "--period", choices=["annual", "monthly", "hourly"],
        help="Pay period for figures (default: your saved default, else annual)",
    )
    parser.add_argument(
        "--remember", action="store_true",
        help="Save this run's --currency/--period as your defaults for later runs (long-term memory)",
    )
    parser.add_argument("--forget", action="store_true", help="Clear your saved defaults before this run")
    parser.add_argument("--answer", action="append", default=[], help="Answer to a clarifying question (repeat, in order)")
    parser.add_argument("--answers-file", type=Path, help="JSON list (in order) or object (question -> answer)")
    parser.add_argument(
        "--review-plan", action="store_true",
        help="Second pause: show the search plan before any Adzuna call, to approve or edit it",
    )
    parser.add_argument(
        "--plan-file", type=Path,
        help='Decision for --review-plan without a terminal: JSON "approve" or '
        '{"title_variants": [...], "where": "...", "max_days_old": 30}',
    )
    parser.add_argument("--out", type=Path, default=config.OUTPUTS_DIR, help="Output folder (default: outputs/)")
    parser.add_argument("--thread-id", help="Checkpoint thread id (default: random)")
    parser.add_argument(
        "--cache-only", action="store_true",
        help="Use only cached Adzuna responses and make no API calls (for demos and re-runs)",
    )
    parser.add_argument("--verbose", action="store_true", help="Debug logging")
    return parser.parse_args(argv)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "run"


def collect_answers(payload: dict[str, Any], args: argparse.Namespace) -> Any:
    """Answers for the clarifying questions: from flags if given, else ask on the terminal."""
    questions = payload.get("questions", [])
    print("\nThe request is ambiguous:", flush=True)
    for reason in payload.get("reasons", []):
        print(f"  - {reason}")
    if args.answers_file:
        return json.loads(args.answers_file.read_text(encoding="utf-8"))
    if args.answer:
        return list(args.answer)
    if not sys.stdin.isatty():
        return None
    answers = []
    try:
        for i, question in enumerate(questions, 1):
            answers.append(input(f"\nQ{i}. {question}\n> ").strip())
    except EOFError:  # input ended (e.g. NUL on Windows, which reports itself as a terminal)
        return None
    return answers


def show_plan(plan: dict[str, Any], max_calls: int) -> None:
    print("\nSearch plan, before any Adzuna call:", flush=True)
    print(f"  Titles:   {'; '.join(plan['title_variants'])}   (up to one Adzuna call each; {max_calls} per run)")
    print(f"  Location: {plan['where'] or '(whole country)'} [{plan['country']}]")
    print(f"  Dates:    last {plan['max_days_old']} days")


def collect_plan_decision(payload: dict[str, Any], args: argparse.Namespace) -> Any:
    """Decision for the plan-review pause: from --plan-file, else asked on the terminal.

    Returns "approve" or a dict of edited fields (planning.apply_plan_review
    validates them), or None when there is no way to ask.
    """
    plan = payload["plan"]
    show_plan(plan, payload.get("max_calls", config.ADZUNA_MAX_CALLS_PER_RUN))
    if args.plan_file:
        return json.loads(args.plan_file.read_text(encoding="utf-8"))
    if not sys.stdin.isatty():
        return None
    print("Press Enter to keep a value, or type a new one.")
    edits: dict[str, Any] = {}
    try:
        titles = input(f"Titles, separated by ';' [{'; '.join(plan['title_variants'])}]\n> ").strip()
        if titles:
            edits["title_variants"] = titles
        where = input(f"Location ('-' for the whole country) [{plan['where'] or 'whole country'}]\n> ").strip()
        if where:
            edits["where"] = "" if where == "-" else where
        days = input(f"Only postings from the last N days [{plan['max_days_old']}]\n> ").strip()
        if days:
            edits["max_days_old"] = days
    except EOFError:  # input ended: never treat that as approval, it would spend Adzuna calls
        return None
    return edits or "approve"


def display_path(path: Path | str) -> str:
    """A path to print or show on screen: relative to the project when it is inside it,
    so output (and screen recordings) never show the user's home folder."""
    p = Path(path)
    try:
        return p.resolve().relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(p)


def write_outputs(state: dict[str, Any], out_root: Path) -> Path:
    """Save brief.json, brief.md, plus metrics.json and postings.json so every figure can be traced."""
    request = state["request"]
    folder = out_root / f"{_slug(request['role'])}-{_slug(request['location'])}-{datetime.now():%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps(state.get("metrics", {}), indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "postings.json").write_text(json.dumps(state.get("postings", []), indent=2, ensure_ascii=False), encoding="utf-8")
    return folder


def build_agent(settings: Settings, *, cache_only: bool, report: Callable[[str], None]) -> tuple[Any, CallTracker]:
    """Compile the agent with real Adzuna and LLM clients. Shared by the CLI and the web app.

    One cache and one call tracker serve the whole run (every search, fetch and
    broaden alike), so the per-run cap covers them together. `cache_only` sets the
    cap to 0: pages already cached are used, nothing is sent to Adzuna.
    Raises ConfigError if a setting is missing; nothing has been called yet then.
    """
    settings.require_complete()
    llm = build_llm(settings)
    cache = ResponseCache(config.ADZUNA_RESPONSES_DIR)
    store = PreferenceStore(config.MEMORY_FILE)   # long-term memory, kept on disk between runs
    tracker = CallTracker(
        max_calls_per_run=0 if cache_only else config.ADZUNA_MAX_CALLS_PER_RUN,
        total_quota=config.ADZUNA_TOTAL_QUOTA,
        usage_file=config.ADZUNA_USAGE_FILE,
        report=report,
    )
    # The tool creates its Adzuna client lazily, on the first search.
    search_tool = make_search_jobs_tool(
        lambda: AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key, cache=cache, tracker=tracker)
    )
    return build_graph(llm, search_tool, store=store), tracker


def run_config(thread_id: str | None = None) -> dict[str, Any]:
    """Config for one run: its checkpoint thread, the memory user and the parallelism cap."""
    return {
        "configurable": {"thread_id": thread_id or str(uuid.uuid4()), "user_id": DEFAULT_USER},
        "max_concurrency": config.LLM_MAX_PARALLEL,   # parallel extract_skills branches at once
    }


def saved_defaults_line() -> str | None:
    saved = load_preferences(PreferenceStore(config.MEMORY_FILE), DEFAULT_USER)
    if not saved:
        return None
    values = ", ".join(f"{k} {v}" for k, v in saved.items())
    return f"Saved defaults (long-term memory): {values}. A value you pass overrides them; --forget clears them."


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # never crash on a character the console can't show
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "anthropic", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # 1. Validate input and keys BEFORE doing anything expensive.
    try:
        request = ScoutRequest(
            role=args.role, location=args.location, seniority=args.seniority,
            work_mode=args.work_mode, currency=args.currency, period=args.period,
        )
    except ValidationError as exc:
        print(f"Invalid request:\n{exc}", file=sys.stderr)
        return 2
    # 2. Clear saved defaults if asked. This must happen BEFORE build_agent, which
    #    loads the memory file into the graph's store.
    if args.forget:
        forget_preferences(PreferenceStore(config.MEMORY_FILE), DEFAULT_USER)
        print("Saved defaults cleared.", flush=True)
    # 3. Build the agent: LLM, Adzuna tool with cache and call budget, store, graph.
    try:
        graph, tracker = build_agent(
            Settings.from_env(), cache_only=args.cache_only, report=lambda message: print(message, flush=True)
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    print(tracker.status_line(), flush=True)
    defaults = saved_defaults_line()
    if defaults:
        print(defaults, flush=True)
    thread = run_config(args.thread_id)

    # 4. Run; if the graph pauses, collect answers and resume on the same thread.
    graph_input: Any = {
        "request": request.model_dump(),
        "review_plan": args.review_plan,
        "remember_preferences": args.remember,
    }
    try:
        while True:
            paused_payload = None
            for update in graph.stream(graph_input, thread, stream_mode="updates"):
                for node, _ in update.items():
                    if node == "__interrupt__":
                        paused_payload = update[node][0].value
                    else:
                        print(f"[done] {node}", flush=True)
            if paused_payload is None:
                break
            if paused_payload.get("kind") == "plan_review":   # pause 2: approve or edit the plan
                decision = collect_plan_decision(paused_payload, args)
                if decision is None:
                    print("\nThe plan needs your approval but there is no terminal to ask on. "
                          "Re-run with --plan-file (JSON \"approve\" or the fields to change). No Adzuna call was made.")
                    print(tracker.summary())
                    return 3
                graph_input = Command(resume=decision)
                continue
            answers = collect_answers(paused_payload, args)   # pause 1: clarifying questions
            if answers is None:
                print("\nAnswers are needed but there is no terminal to ask on. Re-run with --answer (one per question) or --answers-file:")
                for i, q in enumerate(paused_payload.get("questions", []), 1):
                    print(f"  Q{i}. {q}")
                print(tracker.summary())
                return 3
            graph_input = Command(resume=answers)
    except LLMAuthError as exc:
        print(f"Run stopped: {exc}", file=sys.stderr)
        print(tracker.summary())
        return 1

    # 5. Save and show the result.
    state = graph.get_state(thread).values
    folder = write_outputs(state, args.out)
    brief = state["brief"]
    outlook = brief.get("hiring_outlook") or {}
    print(f"\nSummary: {brief['summary']}")
    if outlook:
        agreed = f" ({outlook['votes_for']} of {outlook['votes_total']} model runs agreed)" if (outlook.get("votes_total") or 0) > 1 else ""
        print(f"Hiring outlook: {outlook['label']}{agreed} - {outlook['reason']}")
    for warning in brief["run_notes"]["warnings"]:
        print(f"Warning: {warning}")
    print(f"\nBrief saved to {display_path(folder / 'brief.md')} and {display_path(folder / 'brief.json')}")
    print(tracker.summary())
    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
