"""The Streamlit demo app (app.py), driven headless with Streamlit's AppTest.

No network: the agent is built from the scripted LLM and the fake Adzuna API,
and every file goes to pytest's tmp_path. Skipped if Streamlit is not installed.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import scout.cli  # noqa: E402
from scout import config  # noqa: E402
from scout.adzuna_usage import CallTracker  # noqa: E402
from scout.config import Settings  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.nodes import ScoutNodes  # noqa: E402
from scout.tools import AdzunaClient, make_search_jobs_tool  # noqa: E402
from tests.fakes import NOW, FakeAdzunaSession, adzuna_result, bangalore_results, scripted_llm  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Point outputs, cache and usage file at tmp_path; use fake settings, not the real .env."""
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "SAMPLES_DIR", tmp_path / "samples")  # not the repo's real sample runs
    monkeypatch.setattr(config, "MEMORY_FILE", tmp_path / "memory" / "preferences.json")
    monkeypatch.setattr(config, "ADZUNA_USAGE_FILE", tmp_path / "usage.json")
    fake = Settings.from_env({"ADZUNA_APP_ID": "a", "ADZUNA_APP_KEY": "b", "ANTHROPIC_API_KEY": "c"}, load_env_file=False)
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, *args, **kwargs: fake))
    return tmp_path


def fake_build_agent(session, calls):
    """Stands in for scout.cli.build_agent: same graph, fake LLM and fake Adzuna HTTP."""
    def build(settings, *, cache_only, report):
        calls.append(cache_only)
        tracker = CallTracker(max_calls_per_run=0 if cache_only else config.ADZUNA_MAX_CALLS_PER_RUN, report=report)
        llm = scripted_llm()
        tool = make_search_jobs_tool(lambda: AdzunaClient("id", "key", session=session, tracker=tracker,
                                                          sleep=lambda s: None, now=lambda: NOW))
        return build_graph(llm, tool, nodes=ScoutNodes(llm, tool, now=lambda: NOW)), tracker
    return build


def page_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown) + "\n".join(str(c.value) for c in at.caption)


def test_saved_brief_mode_shows_a_finished_run_without_any_api_call(sandbox, monkeypatch):
    # Make a saved run the way the CLI does: run the (fake) agent, then write_outputs.
    results = bangalore_results(60)
    session = FakeAdzunaSession({"data analyst": results[:40], "business data analyst": results[30:]})
    graph, _ = fake_build_agent(session, [])(None, cache_only=False, report=lambda m: None)
    thread = {"configurable": {"thread_id": "saved"}}
    graph.invoke({"request": {"role": "Data Analyst", "location": "Bangalore", "seniority": None,
                              "work_mode": "any", "currency": None, "period": "annual"}}, thread)
    scout.cli.write_outputs(graph.get_state(thread).values, config.OUTPUTS_DIR)
    calls_before = len(session.calls)

    at = AppTest.from_file(APP).run(timeout=30)

    assert not at.exception
    text = page_text(at)
    assert "Data Analyst · Bangalore" in text and "Competitive" in text
    assert "Postings analysed" in text and ">60<" in text           # KPI tile from metrics.json
    assert "High confidence" in text                                # insight chips
    assert len(session.calls) == calls_before                       # opening a saved run calls nothing


def test_saved_brief_mode_lists_the_committed_samples_first(sandbox):
    import shutil
    sample = Path(__file__).resolve().parent.parent / "samples" / "data-analyst-bangalore"
    if not (sample / "brief.json").exists():
        pytest.skip("samples/data-analyst-bangalore has not been generated")
    shutil.copytree(sample, sandbox / "samples" / "data-analyst-bangalore")
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert at.selectbox[0].value.name == "data-analyst-bangalore"
    assert "Data Analyst · Bangalore" in page_text(at)


def test_live_adzuna_calls_need_confirmation(sandbox, monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(scout.cli, "build_agent", fake_build_agent(FakeAdzunaSession(), calls))
    at = AppTest.from_file(APP).run(timeout=30)
    at.sidebar.radio[0].set_value("Run the agent").run(timeout=30)

    at.toggle[0].set_value(False)                                   # cache only OFF, box not ticked
    at.button[0].click().run(timeout=30)

    assert calls == []                                              # the agent was not even built
    assert any("tick the confirmation box" in w.value for w in at.warning)


def test_ambiguous_request_pauses_for_answers_then_resumes_to_a_brief(sandbox, monkeypatch):
    us = [adzuna_result(i, title="Software Engineer", company=f"Co {i}", location="Austin, TX",
                        salary_min=110_000, salary_max=130_000, description="Java, AWS and SQL.") for i in range(40)]
    session = FakeAdzunaSession({"software engineer": us})
    calls: list[bool] = []
    monkeypatch.setattr(scout.cli, "build_agent", fake_build_agent(session, calls))

    at = AppTest.from_file(APP).run(timeout=30)
    at.sidebar.radio[0].set_value("Run the agent").run(timeout=30)
    at.text_input[0].set_value("Engineer")
    at.text_input[1].set_value("Texas")
    at.toggle[0].set_value(False)
    at.checkbox[0].check()
    at.button[0].click().run(timeout=60)

    assert not at.exception and calls == [False]
    assert "The request is ambiguous" in page_text(at)              # the interrupt, shown as a form
    answers = [w for w in at.text_input if w.key and w.key.startswith("answer_")]
    assert 1 <= len(answers) <= 3
    for widget, answer in zip(answers, ["Software engineering", "All of Texas", "Mid-level"]):
        widget.set_value(answer)
    next(b for b in at.button if b.label == "Answer and resume").click().run(timeout=60)

    # Second pause (on by default in the app): the plan, before any Adzuna call.
    assert not at.exception
    assert "Review the search plan" in page_text(at)
    assert session.calls == []                                      # nothing searched before approval
    titles = next(w for w in at.text_area if w.label.startswith("Job titles"))
    titles.set_value("Software Engineer")                           # the user drops "Software Developer"
    next(b for b in at.button if b.label == "Approve and search").click().run(timeout=60)

    assert not at.exception
    assert [params["title_only"] for _, params in session.calls] == ["Software Engineer"]
    text = page_text(at)
    assert "Software Engineer · Texas" in text                      # resumed on the same thread, refined role
    assert any("API call(s)" in s.value for s in at.success)        # the Adzuna summary line
    assert list((sandbox / "outputs").glob("*/brief.json"))         # saved like a CLI run


def test_card_colours_follow_the_configured_theme_not_the_browser(monkeypatch):
    """config.toml sets base = "light"; a browser in dark mode must not get dark cards on a light page."""
    import importlib.util
    import types

    import streamlit as st

    spec = importlib.util.spec_from_file_location("demo_app", APP)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)   # defines functions only; the page is drawn by main()
    dark_browser = types.SimpleNamespace(theme=types.SimpleNamespace(type="dark"))
    monkeypatch.setattr(st, "context", dark_browser)

    monkeypatch.setattr(st, "get_option", lambda name: "light" if name == "theme.base" else None)
    assert app.current_theme() == app.THEMES["light"]
    monkeypatch.setattr(st, "get_option", lambda name: None)      # no base theme configured
    assert app.current_theme() == app.THEMES["dark"]
