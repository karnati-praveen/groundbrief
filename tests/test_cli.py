"""The CLI's pause loop, driven end to end with the scripted LLM and the fake Adzuna API.

Covers the second pause (--review-plan): the plan is printed before any Adzuna
call, a --plan-file decision resumes the run, and without a terminal or a
--plan-file the CLI stops with exit code 3 having spent nothing.
"""

import json

import pytest

from scout import cli, config
from scout.adzuna_usage import CallTracker
from scout.graph import build_graph
from scout.memory import PreferenceStore
from scout.nodes import ScoutNodes
from scout.tools import AdzunaClient, make_search_jobs_tool
from tests.fakes import NOW, FakeAdzunaSession, adzuna_result, bangalore_results, scripted_llm


@pytest.fixture(autouse=True)
def private_memory_file(tmp_path, monkeypatch):
    """Never read or write the real .cache/memory file in tests."""
    monkeypatch.setattr(config, "MEMORY_FILE", tmp_path / "memory" / "preferences.json")


def use_fake_agent(monkeypatch, session):
    """Replace the real LLM and Adzuna clients behind cli.build_agent with fakes (same store as the CLI)."""
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: None))

    def build(settings, *, cache_only, report):
        tracker = CallTracker(max_calls_per_run=config.ADZUNA_MAX_CALLS_PER_RUN, report=report)
        llm = scripted_llm()
        tool = make_search_jobs_tool(lambda: AdzunaClient("id", "key", session=session, tracker=tracker,
                                                          sleep=lambda s: None, now=lambda: NOW))
        store = PreferenceStore(config.MEMORY_FILE)
        return build_graph(llm, tool, store=store, nodes=ScoutNodes(llm, tool, now=lambda: NOW)), tracker

    monkeypatch.setattr(cli, "build_agent", build)


def test_remember_then_forget_across_separate_cli_runs(monkeypatch, tmp_path, capsys):
    use_fake_agent(monkeypatch, FakeAdzunaSession({"data analyst": bangalore_results(40)}))
    base = ["--role", "Data Analyst", "--location", "Bangalore", "--out", str(tmp_path / "out")]

    assert cli.run([*base, "--currency", "USD", "--remember"]) == 0
    capsys.readouterr()
    assert cli.run(base) == 0                                    # a new run, a new graph: memory comes from the file
    out = capsys.readouterr().out
    assert "Saved defaults (long-term memory): currency USD" in out
    newest = max((tmp_path / "out").glob("*/brief.json"), key=lambda p: p.stat().st_mtime_ns)
    assert json.loads(newest.read_text(encoding="utf-8"))["recommendations"]["salary_band"]["currency"] == "USD"

    assert cli.run([*base, "--forget"]) == 0
    out = capsys.readouterr().out
    assert "Saved defaults cleared." in out and "Saved defaults (long-term memory)" not in out


def test_review_plan_with_a_plan_file_edits_the_plan_before_searching(monkeypatch, tmp_path, capsys):
    session = FakeAdzunaSession({"data analyst": bangalore_results(40)})
    use_fake_agent(monkeypatch, session)
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps({"title_variants": ["Data Analyst"], "max_days_old": 14}), encoding="utf-8")

    code = cli.run(["--role", "Data Analyst", "--location", "Bangalore", "--review-plan",
                    "--plan-file", str(plan_file), "--out", str(tmp_path / "out")])

    out = capsys.readouterr().out
    assert code == 0
    assert "Search plan, before any Adzuna call:" in out and "Business Data Analyst" in out   # the model's plan, shown
    assert [params["title_only"] for _, params in session.calls] == ["Data Analyst"]           # only the kept title
    assert session.calls[0][1]["max_days_old"] == 14
    brief_md = next((tmp_path / "out").glob("*/brief.md")).read_text(encoding="utf-8")
    assert "Search plan review: Search plan edited by the user" in brief_md


def test_review_plan_without_a_terminal_or_plan_file_stops_before_any_call(monkeypatch, tmp_path, capsys):
    session = FakeAdzunaSession({"data analyst": bangalore_results(40)})
    use_fake_agent(monkeypatch, session)

    code = cli.run(["--role", "Data Analyst", "--location", "Bangalore", "--review-plan", "--out", str(tmp_path)])

    assert code == 3
    assert session.calls == []                                   # the plan was never run
    assert "No Adzuna call was made" in capsys.readouterr().out
    assert not list(tmp_path.glob("*/brief.json"))


def test_input_that_ends_early_is_never_taken_as_plan_approval(monkeypatch, tmp_path, capsys):
    # On Windows, NUL reports itself as a terminal, so input() is reached and raises EOFError.
    session = FakeAdzunaSession({"data analyst": bangalore_results(40)})
    use_fake_agent(monkeypatch, session)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": (_ for _ in ()).throw(EOFError()))

    code = cli.run(["--role", "Data Analyst", "--location", "Bangalore", "--review-plan", "--out", str(tmp_path)])

    assert code == 3 and session.calls == []
    assert "No Adzuna call was made" in capsys.readouterr().out


def test_clarify_then_plan_review_both_answered_from_files(monkeypatch, tmp_path, capsys):
    us = [adzuna_result(i, title="Software Engineer", company=f"Co {i}", location="Austin, TX",
                        salary_min=110_000, salary_max=130_000) for i in range(40)]
    session = FakeAdzunaSession({"software engineer": us, "software developer": us[:10]})
    use_fake_agent(monkeypatch, session)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(["Software", "All of Texas", "Mid-level"]), encoding="utf-8")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(json.dumps("approve"), encoding="utf-8")

    code = cli.run(["--role", "Engineer", "--location", "Texas", "--answers-file", str(answers),
                    "--review-plan", "--plan-file", str(plan_file), "--out", str(tmp_path / "out")])

    assert code == 0
    brief = json.loads(next((tmp_path / "out").glob("*/brief.json")).read_text(encoding="utf-8"))
    assert brief["role"] == "Software Engineer"
    assert [a["answer"] for a in brief["run_notes"]["answers"]] == ["Software", "All of Texas", "Mid-level"]
    assert brief["run_notes"]["plan_review"] == "Search plan approved by the user without changes."


def test_paths_are_shown_relative_to_the_project():
    from scout import config
    from scout.cli import display_path
    assert display_path(config.PROJECT_ROOT / "outputs" / "run-1" / "brief.md") == "outputs/run-1/brief.md"
    assert "Users" not in display_path(config.SAMPLES_DIR / "engineer-texas")
