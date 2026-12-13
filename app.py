"""Groundbrief (talent-market scout agent): web demo (Streamlit).

    streamlit run app.py

Two modes, chosen in the sidebar:
- Saved brief: opens a finished run from samples/ (the two committed runs) or
  outputs/ (your own runs): brief.json, metrics.json, postings.json. It makes
  no API calls at all, so it is the safest demo.
- Run the agent: runs the same LangGraph agent as the CLI (scout.cli.build_agent).
  "Cache only" is on by default, so no Adzuna calls are made. Turning it off
  asks you to confirm first. Both pauses appear as forms, and submitting one
  resumes the paused run on the same thread with Command(resume=...), exactly
  like the CLI: the clarify interrupt (ambiguous request) and, if "Review the
  search plan" is on (the default), the plan-review interrupt before any search.
  "Remember" saves the currency and pay period in the long-term memory Store.

The app adds no agent logic and computes no figures: every number shown is
read from metrics.json / brief.json, which the agent computed in Python.
Keys are read from .env by Settings and are never displayed.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from scout import config
from scout.adzuna_usage import CallTracker
from scout.brief import count_range
from scout.cli import build_agent, display_path, run_config, write_outputs
from scout.config import ConfigError, Settings
from scout.llm import LLMAuthError
from scout.memory import DEFAULT_USER, PreferenceStore, load_preferences
from scout.schemas import ScoutRequest

# ===========================================================================
# 1. Colours. Validated with the dataviz palette checker (light and dark).
#    Each chart shows one measure, so it uses one hue; value labels sit on
#    every bar because orange and aqua are below 3:1 contrast on white.
# ===========================================================================
THEMES = {
    "light": {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "violet": "#6a4ce2", "yellow": "#f2a600",
              "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "card": "#ffffff", "border": "rgba(11,11,11,0.10)", "brand": "#1757ac"},
    "dark": {"blue": "#338ced", "orange": "#e76624", "aqua": "#00a888", "violet": "#9887ef", "yellow": "#d28e05",
             "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "card": "#191919", "border": "rgba(255,255,255,0.10)", "brand": "#5c9ded"},
}
# Status colours (never reused for data) always come with an icon and a label.
OUTLOOK_STYLE = {"Favourable": ("#0aac23", "#ffffff", "▲"), "Competitive": ("#fbb315", "#0b0b0b", "◆"),
                 "Hard to fill": ("#dc3c3d", "#ffffff", "▼")}
# Confidence is ordered, so it uses steps of one blue ramp, darkest = most certain.
CONFIDENCE_STYLE = {"High": ("#1757ac", "#ffffff"), "Medium": ("#2370cd", "#ffffff"), "Low": ("#84b9f3", "#0b0b0b")}
PIPELINE = ["intake", "clarify", "plan", "review_plan", "fetch", "broaden", "extract_skills", "analyse", "brief"]
PAUSED_AT = {"clarification": ("clarify", "waiting for answers"), "plan_review": ("review_plan", "waiting for your approval")}


def current_theme() -> dict[str, str]:
    """Colours for the cards and charts, matching the theme Streamlit actually draws.

    .streamlit/config.toml fixes the base theme (light), so that wins; the browser's
    own preference (st.context.theme) is used only when no base theme is configured.
    Otherwise a computer in dark mode would get dark cards on a light page.
    """
    try:
        configured = st.get_option("theme.base")
    except Exception:  # noqa: BLE001 - option missing in some Streamlit versions
        configured = None
    theme_type = configured or getattr(getattr(st.context, "theme", None), "type", None)
    return THEMES["dark" if theme_type == "dark" else "light"]


def css(t: dict[str, str]) -> str:
    return f"""<style>
    .masthead {{display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: .8rem 2rem;
                position: relative; padding-bottom: 1.1rem; margin-bottom: 1.5rem; border-bottom: 1px solid {t['border']};}}
    .masthead::after {{content: ""; position: absolute; left: 0; bottom: -2px; width: 4.5rem; height: 3px;
                background: {t['brand']};}}
    .masthead .eyebrow {{color: {t['brand']}; font-size: .74rem; font-weight: 700; letter-spacing: .16em;
                text-transform: uppercase;}}
    .masthead .wordmark {{font-family: "Source Serif", Georgia, serif; color: {t['ink']}; font-size: 2.9rem;
                font-weight: 600; line-height: 1.05; letter-spacing: -.02em; margin: .3rem 0 .45rem;}}
    .masthead .lede {{color: {t['ink2']}; font-size: 1.05rem; margin: 0;}}
    .masthead .meta {{color: {t['ink2']}; font-size: .8rem; line-height: 1.7; text-align: right;}}
    .card {{background: {t['card']}; border: 1px solid {t['border']}; border-radius: 14px; padding: 1rem 1.1rem;
            margin-bottom: .8rem;}}
    .tile {{background: {t['card']}; border: 1px solid {t['border']}; border-top: 5px solid var(--accent);
            border-radius: 14px; padding: .8rem 1rem; height: 100%;}}
    .tile .label {{color: {t['ink2']}; font-size: .85rem;}} .tile .value {{color: {t['ink']}; font-size: 1.7rem;
            font-weight: 700; line-height: 1.2;}} .tile .sub {{color: {t['ink2']}; font-size: .8rem;}}
    .chip {{display: inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
            margin: 0 .3rem .3rem 0;}}
    .chip.outline {{border: 1px dashed {t['axis']}; color: {t['ink2']};}}
    .badge {{display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700;}}
    .muted {{color: {t['ink2']}; font-size: .85rem;}}
    </style>"""


def chip(text: str, bg: str, fg: str = "#ffffff") -> str:
    return f'<span class="chip" style="background:{bg};color:{fg}">{html.escape(text)}</span>'


# ===========================================================================
# 2. Data helpers (pure functions, unit-tested in tests/test_app.py)
# ===========================================================================
def list_saved_runs(folder: Path) -> list[Path]:
    """Run folders that contain a brief, newest first."""
    if not folder.exists():
        return []
    runs = [p for p in folder.iterdir() if (p / "brief.json").exists() and (p / "metrics.json").exists()]
    return sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True)


def load_run(folder: Path) -> dict[str, Any]:
    """brief, metrics and postings of one saved run (postings may be missing)."""
    def read(name: str, default: Any) -> Any:
        path = folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default
    return {"brief": read("brief.json", {}), "metrics": read("metrics.json", {}),
            "postings": read("postings.json", []), "folder": folder}


def age_buckets(demand: dict[str, Any]) -> list[dict[str, Any]]:
    """Postings by age, in natural order, from the agent's cumulative counts."""
    d7, d14, d30 = demand["within_7_days"], demand["within_14_days"], demand["within_30_days"]
    older = demand["total_postings"] - d30 - demand["undated"]
    rows = [("0-7 days", d7), ("8-14 days", d14 - d7), ("15-30 days", d30 - d14), ("Over 30 days", older),
            ("No date", demand["undated"])]
    return [{"age": label, "postings": n} for label, n in rows if n > 0 or label.startswith(("0", "8", "15"))]


def money(value: float | None, currency: str) -> str:
    return "n/a" if value is None else f"{currency} {value:,.0f}"


def share(n: int, total: int) -> str:
    return f"{round(100 * n / total)}%" if total else "0%"


# ===========================================================================
# 3. Charts: ranked horizontal bars, one hue each, value label on every bar,
#    hover tooltip, recessive axis and grid.
# ===========================================================================
def bar_chart(rows: list[dict[str, Any]], label: str, value: str, color: str, t: dict[str, str], *,
              fmt: str = "d", ranked: bool = True, tooltip_extra: list[str] | None = None) -> alt.Chart:
    df = pd.DataFrame(rows)
    order = "-x" if ranked else list(df[label])
    tooltip = [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=fmt)] + [
        alt.Tooltip(f"{c}:Q") for c in (tooltip_extra or [])]
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=230, labelColor=t["ink"], domainColor=t["axis"], ticks=False)),
        x=alt.X(f"{value}:Q", title=None, axis=alt.Axis(format=fmt, labelColor=t["ink2"], gridColor=t["grid"],
                                                       domain=False, ticks=False, tickCount=4)),
        tooltip=tooltip,
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=4, size=16)
    labels = base.mark_text(align="left", dx=5, color=t["ink"], fontWeight=600).encode(text=alt.Text(f"{value}:Q", format=fmt))
    return (bars + labels).properties(height=max(110, 30 * len(df))).configure(background="transparent").configure_view(strokeWidth=0)


def show_chart(title: str, rows: list[dict[str, Any]], label: str, value: str, color: str, t: dict[str, str], **kw) -> None:
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("No data.")
        return
    st.altair_chart(bar_chart(rows, label, value, color, t, **kw), width="stretch", theme=None)
    with st.expander("Show as table"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ===========================================================================
# 4. The brief
# ===========================================================================
def render_brief(run: dict[str, Any]) -> None:
    t = current_theme()
    brief, metrics, postings = run["brief"], run["metrics"], run["postings"]
    notes, rec = brief["run_notes"], brief["recommendations"]
    demand, pay = metrics["demand"], metrics["pay"]
    total = demand["total_postings"]

    # Header: role, outlook badge (status colour + icon + label), provenance.
    outlook = brief.get("hiring_outlook")
    badge = ""
    if outlook:
        bg, fg, icon = OUTLOOK_STYLE.get(outlook["label"], ("#666666", "#ffffff", "●"))
        badge = f'<span class="badge" style="background:{bg};color:{fg}">{icon} {html.escape(outlook["label"])}</span>'
        if (outlook.get("votes_total") or 0) > 1:   # self-consistency vote over independent judgement draws
            badge += f' <span class="muted">{outlook["votes_for"]} of {outlook["votes_total"]} model runs agreed</span>'
    st.markdown(
        f'<div class="card"><h2 style="margin:0">{html.escape(brief["role"])} · {html.escape(brief["location"])}</h2>'
        f'<p class="muted">{total} postings from the Adzuna Jobs API, as of {html.escape(metrics["as_of"])} · '
        f'model {html.escape(notes["model"])} · generated {html.escape(notes["generated_at"])}</p>'
        f'{badge} <span style="margin-left:.5rem">{html.escape(outlook["reason"]) if outlook else ""}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="card">{html.escape(brief["summary"])}</div>', unsafe_allow_html=True)
    if not total:
        return

    # KPI tiles: the headline numbers, read straight from metrics.json.
    band = rec.get("salary_band")
    per = {"annual": "yr", "monthly": "mo", "hourly": "hr"}.get(pay["period"], pay["period"])
    pay_value = f"{pay['median']:,.0f}" if pay["median"] is not None else "n/a"
    pay_sub = f"middle 50%: {pay['p25']:,.0f} to {pay['p75']:,.0f}" if pay["p25"] is not None else "too few postings show pay"
    pay_conf = next((i["confidence"] for i in brief["insights"] if i["id"] == "pay_range"), None)
    # When Adzuna had more matching postings than were fetched, say how big the open market is.
    sampled = demand.get("market_total_min") is not None and not demand.get("sample_complete", True)
    analysed_sub = (f"newest of {count_range(demand['market_total_min'], demand['market_total_max'])} open on Adzuna"
                    if sampled else f"{notes['duplicates_removed']} duplicates removed")
    tiles = [
        ("Postings analysed", f"{total:,}", analysed_sub, t["blue"]),
        ("Employers", f"{demand['distinct_employers']:,}", f"top 5 hold {round(100 * demand['top5_employer_share'])}%", t["violet"]),
        ("Posted in last 7 days", share(demand["within_7_days"], total),
         f"{demand['within_7_days']} of {total} postings" + (" · newest-first sample" if sampled else ""), t["aqua"]),
        (f"Median pay ({pay['currency']}/{per})", pay_value, pay_sub + (f" · {pay_conf} confidence" if pay_conf else ""), t["orange"]),
        ("Pay disclosed", share(pay["postings_with_pay"], total), f"{pay['postings_with_pay']} of {total} postings", t["yellow"]),
    ]
    for col, (label, value, sub, accent) in zip(st.columns(len(tiles)), tiles):
        col.markdown(
            f'<div class="tile" style="--accent:{accent}"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")

    # Charts, 2 x 2.
    left, right = st.columns(2)
    with left:
        # Share of the postings whose Adzuna snippet names any skill (same basis as the skills insight).
        named = metrics["skills"]["postings_with_skills"] or 1
        skills = [{"skill": s["name"], "share": s["postings"] / named, "postings": s["postings"]}
                  for s in metrics["skills"]["top_skills"][:10]]
        show_chart(f"Top skills (share of the {metrics['skills']['postings_with_skills']} postings naming any skill)",
                   skills, "skill", "share", t["blue"], t, fmt=".0%", tooltip_extra=["postings"])
        show_chart("Posting freshness", age_buckets(demand), "age", "postings", t["aqua"], t, ranked=False)
    with right:
        employers = [{"employer": e["name"], "postings": e["postings"]} for e in demand["top_employers"][:10]]
        show_chart("Top employers (postings)", employers, "employer", "postings", t["violet"], t)
        titles = [{"title": x["title"], "postings": x["postings"]} for x in metrics["top_titles"][:8]]
        show_chart("Most common job titles (postings)", titles, "title", "postings", t["orange"], t)

    # Insights with confidence chips (label + colour) and posting counts.
    st.subheader("Insights")
    for ins in brief["insights"]:
        bg, fg = CONFIDENCE_STYLE.get(ins["confidence"], ("#666666", "#ffffff"))
        st.markdown(
            f'<div class="card">{chip(ins["confidence"] + " confidence", bg, fg)}'
            f'<span class="muted">{ins["posting_count"]} postings</span><br>{html.escape(ins["statement"])}'
            + (f'<br><i class="muted">{html.escape(ins["implication"])}</i>' if ins.get("implication") else "")
            + "</div>",
            unsafe_allow_html=True,
        )

    # Recommendations.
    st.subheader("Recommendations")
    skill_chips = "".join(chip(s["name"], t["blue"]) for s in rec["top_skills"])
    band_text = (f"{money(band['low'], band['currency'])} to {money(band['high'], band['currency'])} per "
                 f"{band['period'].replace('annual', 'year')} (median {money(band['median'], band['currency'])}). "
                 f"{band['basis']}" if band else "Not enough postings disclose pay to recommend a band.")
    st.markdown(
        f'<div class="card"><b>Job title:</b> {html.escape(rec["job_title"])}<br>'
        f'<span class="muted">{html.escape(rec["title_rationale"])}</span><br><br>'
        f'<b>Salary band:</b> {html.escape(band_text)}<br><br><b>Top skills:</b><br>{skill_chips}</div>',
        unsafe_allow_html=True,
    )

    # Run notes: everything needed to trace and trust the figures.
    with st.expander("Run notes: questions, searches, Adzuna calls, assumptions, warnings"):
        st.markdown(
            f"Postings fetched **{notes['postings_fetched']}**, duplicates removed **{notes['duplicates_removed']}**, "
            f"analysed **{notes['postings_analysed']}** · broadening attempts **{notes['broaden_attempts']}** · "
            f"Adzuna API calls **{notes.get('adzuna_api_calls', 0)}**, pages from cache **{notes.get('adzuna_cache_hits', 0)}**"
        )
        for qa in notes["answers"]:
            st.markdown(f"- **Q:** {qa['question']}  \n  **A:** {qa['answer']}")
        if notes.get("plan_review"):
            st.markdown(f"- **Search plan review:** {notes['plan_review']}")
        if notes["queries"]:
            st.dataframe(pd.DataFrame(notes["queries"]), hide_index=True, width="stretch")
        for a in notes["assumptions"]:
            st.markdown(f"- {a}")
        for w in notes["warnings"]:
            st.warning(w)

    # The postings behind every number.
    if postings:
        with st.expander(f"The {len(postings)} postings behind these figures"):
            table = pd.DataFrame([{
                "Title": p["title"], "Company": p["company"], "Location": p["location"],
                "Posted": (p.get("created") or "")[:10],
                "Salary": "" if not (p["salary_min"] or p["salary_max"]) else
                f"{p['currency']} {p['salary_min'] or p['salary_max']:,.0f} to {p['salary_max'] or p['salary_min']:,.0f}"
                + (" (Adzuna estimate, excluded)" if p["salary_is_predicted"] else ""),
                "Link": p["url"],
            } for p in postings])
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="open")})
    else:
        st.caption("This run folder has no postings.json, so the table of postings is not shown. "
                   "The figures above come from metrics.json.")

    folder = run.get("folder")
    if folder and (Path(folder) / "brief.md").exists():
        st.download_button("Download brief.md", (Path(folder) / "brief.md").read_text(encoding="utf-8"),
                           file_name="brief.md")
        st.caption(f"Saved in {display_path(folder)}")


# ===========================================================================
# 5. Running the agent (same graph as the CLI), with the interrupt as a form
# ===========================================================================
def pipeline_html(done: list[str], status: str, paused_kind: str = "clarification") -> str:
    """One chip per node: done (green), the paused node (amber), skipped / not reached (dashed).
    extract_skills runs once per chunk in parallel; its chip shows how many ran."""
    paused_node, waiting = PAUSED_AT.get(paused_kind, PAUSED_AT["clarification"])
    chips = []
    for node in PIPELINE:
        if node in done:
            runs = done.count(node)
            chips.append(chip(f"✓ {node}" + (f" ×{runs} in parallel" if node == "extract_skills" and runs > 1 else ""), "#0aac23"))
        elif status == "paused" and node == paused_node:
            chips.append(chip(f"⏸ {node}: {waiting}", "#fbb315", "#0b0b0b"))
        else:
            chips.append(f'<span class="chip outline">{"skipped" if status == "done" else "·"} {node}</span>')
    return " → ".join(chips)


def advance(graph_input: Any) -> None:
    """Stream the graph until it pauses or ends, then store the outcome in the session."""
    run = st.session_state.agent
    progress = st.empty()
    paused = None
    with st.status("The agent is working…", expanded=True) as box:
        try:
            for update in run["graph"].stream(graph_input, run["thread"], stream_mode="updates"):
                for node in update:
                    if node == "__interrupt__":
                        paused = update[node][0].value
                    else:
                        run["done"].append(node)
                        box.write(f"✓ {node}")
                        progress.markdown(pipeline_html(run["done"], "running"), unsafe_allow_html=True)
        except LLMAuthError as exc:  # bad key / model / endpoint: stops at the first LLM call
            run.update(status="error", error=str(exc))
            box.update(label="Run stopped", state="error")
            return
    if paused is not None:
        run.update(status="paused", payload=paused)
        return
    state = run["graph"].get_state(run["thread"]).values
    folder = write_outputs(state, config.OUTPUTS_DIR)
    run.update(status="done", result={"brief": state["brief"], "metrics": state["metrics"],
                                      "postings": state.get("postings", []), "folder": folder})


def start_run(request: ScoutRequest, cache_only: bool, *, review_plan: bool = False, remember: bool = False) -> None:
    log: list[str] = []
    try:
        graph, tracker = build_agent(Settings.from_env(), cache_only=cache_only, report=log.append)
    except ConfigError as exc:
        st.session_state.agent = {"status": "error", "error": str(exc), "done": [], "log": log}
        return
    st.session_state.agent = {"graph": graph, "tracker": tracker, "log": log, "done": [], "status": "running",
                              "thread": run_config()}
    advance({"request": request.model_dump(), "review_plan": review_plan, "remember_preferences": remember})


def plan_review_form(payload: dict[str, Any]) -> None:
    """The second pause: the plan, before any Adzuna call. Approve it as is, or edit it and then approve."""
    plan = payload["plan"]
    st.markdown(
        '<div class="card"><b>⏸ Review the search plan (LangGraph interrupt). Nothing has been searched yet.</b><br>'
        f'<span class="muted">Each title costs up to one Adzuna call; a run may make {payload.get("max_calls", 4)}. '
        f'At most {payload.get("max_titles", 4)} titles are kept.</span></div>', unsafe_allow_html=True)
    with st.form("plan_review"):
        titles = st.text_area("Job titles to search (one per line)", "\n".join(plan["title_variants"]))
        c1, c2 = st.columns(2)
        where = c1.text_input(f"Location in {plan['country'].upper()} (empty = whole country)", plan["where"])
        days = c2.number_input("Only postings from the last N days", min_value=7, max_value=60, value=int(plan["max_days_old"]))
        if st.form_submit_button("Approve and search", type="primary"):
            edits: dict[str, Any] = {}
            new_titles = [t.strip() for t in titles.splitlines() if t.strip()]
            if new_titles != plan["title_variants"]:
                edits["title_variants"] = new_titles
            if where.strip() != plan["where"]:
                edits["where"] = where.strip()
            if int(days) != int(plan["max_days_old"]):
                edits["max_days_old"] = int(days)
            advance(Command(resume=edits or "approve"))
            st.rerun()


def agent_view() -> None:
    settings = Settings.from_env()
    usage = CallTracker(total_quota=config.ADZUNA_TOTAL_QUOTA, usage_file=config.ADZUNA_USAGE_FILE)
    with st.form("request"):
        c1, c2, c3 = st.columns(3)
        role = c1.text_input("Role", "Data Analyst")
        location = c2.text_input("Location", "Bangalore")
        seniority = c3.text_input("Seniority (optional)", "")
        c4, c5, c6 = st.columns(3)
        work_mode = c4.selectbox("Work mode", ["any", "remote", "hybrid", "onsite"])
        currency = c5.text_input("Currency (optional, 3 letters; empty = saved default or local)", "")
        period_choice = c6.selectbox("Pay period", ["saved default (else annual)", "annual", "monthly", "hourly"])
        period = None if period_choice.startswith("saved") else period_choice
        cache_only = st.toggle("Cache only: use saved Adzuna pages and make no Adzuna calls", value=True)
        review_plan = st.toggle("Review the search plan before any Adzuna call (second pause)", value=True)
        confirmed = st.checkbox(
            f"I understand this run may use up to {min(config.ADZUNA_MAX_CALLS_PER_RUN, usage.quota_left or 0)} real "
            f"Adzuna calls ({usage.quota_left} of {config.ADZUNA_TOTAL_QUOTA} left). Only needed when cache only is off."
        )
        remember = st.checkbox("Remember this currency and pay period as my defaults (long-term memory)")
        st.caption(f"Both modes call the LLM ({settings.llm_model or 'not configured'}), about 10-16 requests per run.")
        submitted = st.form_submit_button("Run the agent", type="primary")
    if submitted:
        if not cache_only and not confirmed:
            st.warning("Cache only is off: tick the confirmation box first, so no Adzuna call is made by accident.")
        else:
            try:
                request = ScoutRequest(role=role, location=location, seniority=seniority or None,
                                       work_mode=work_mode, currency=currency or None, period=period)
            except Exception as exc:
                st.error(f"Invalid request: {exc}")
            else:
                start_run(request, cache_only, review_plan=review_plan, remember=remember)
                st.rerun()  # redraw from the session state: the live progress widgets were temporary

    run = st.session_state.get("agent")
    if not run:
        return
    st.markdown(pipeline_html(run["done"], run["status"], (run.get("payload") or {}).get("kind", "clarification")),
                unsafe_allow_html=True)
    if run["log"]:
        with st.expander(f"Adzuna activity this run ({len(run['log'])})"):
            st.code("\n".join(run["log"]), language=None)
    if run["status"] == "error":
        st.error(run["error"])
    elif run["status"] == "paused" and run["payload"].get("kind") == "plan_review":
        plan_review_form(run["payload"])
    elif run["status"] == "paused":
        payload = run["payload"]
        st.markdown(
            '<div class="card"><b>⏸ The request is ambiguous, so the agent paused (LangGraph interrupt).</b><br>'
            + "".join(f'<span class="muted">• {html.escape(r)}</span><br>' for r in payload.get("reasons", []))
            + "</div>", unsafe_allow_html=True)
        with st.form("answers"):
            answers = [st.text_input(q, key=f"answer_{i}") for i, q in enumerate(payload["questions"])]
            if st.form_submit_button("Answer and resume", type="primary"):
                advance(Command(resume=answers))
                st.rerun()
    elif run["status"] == "done":
        st.success(run["tracker"].summary())
        render_brief(run["result"])


# ===========================================================================
# 6. Page
# ===========================================================================
def main() -> None:
    st.set_page_config(page_title="Groundbrief", page_icon="🧭", layout="wide")
    st.markdown(css(current_theme()), unsafe_allow_html=True)
    st.markdown('<div class="masthead"><div><div class="eyebrow">Talent-market scout agent</div>'
                '<div class="wordmark" role="heading" aria-level="1">Groundbrief</div>'
                '<p class="lede">Live job postings → computed market figures → a hiring brief.</p></div>'
                '<div class="meta">LangGraph agent · Adzuna Jobs API<br>Every number computed in Python</div></div>',
                unsafe_allow_html=True)

    with st.sidebar:
        mode = st.radio("Mode", ["Saved brief", "Run the agent"],
                        captions=["Opens a finished run. No API calls.", "Runs the agent. Cache only by default."])
        usage = CallTracker(total_quota=config.ADZUNA_TOTAL_QUOTA, usage_file=config.ADZUNA_USAGE_FILE)
        st.markdown("**Adzuna calls**")
        st.progress(min(1.0, usage.total_calls / config.ADZUNA_TOTAL_QUOTA),
                    text=f"{usage.total_calls} of {config.ADZUNA_TOTAL_QUOTA} used · {usage.quota_left} left")
        st.caption(f"Cap: {config.ADZUNA_MAX_CALLS_PER_RUN} calls per run. Counted in .cache/adzuna/usage.json.")
        saved = load_preferences(PreferenceStore(config.MEMORY_FILE), DEFAULT_USER)
        st.markdown("**Saved defaults** (long-term memory)")
        st.caption(", ".join(f"{k}: {v}" for k, v in saved.items()) if saved
                   else "None yet. Tick “Remember” when running the agent to save a currency or pay period.")

    if mode == "Saved brief":
        # The committed sample runs first, then your own runs (newest first in each).
        runs = list_saved_runs(config.SAMPLES_DIR) + list_saved_runs(config.OUTPUTS_DIR)
        if not runs:
            st.info("No saved runs yet. Run the agent (here or with `python -m scout`) to create one in outputs/.")
            return
        choice = st.selectbox("Saved run", runs, format_func=lambda p: f"{p.parent.name}/{p.name}")
        render_brief(load_run(choice))
    else:
        agent_view()


if __name__ == "__main__":
    main()
