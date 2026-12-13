"""End-to-end runs of the compiled graph with a scripted LLM and mocked Adzuna data.

Covers: a clear request (no pause), an ambiguous request (interrupt + resume on
the same thread), broadening at most twice, a fatal API error, batching over 200
postings, and the fallback path when every LLM call fails.
"""

import pytest
from langgraph.types import Command

from scout import config
from scout.graph import build_graph
from scout.nodes import ScoutNodes
from scout.schemas import (
    BriefJudgement, ClaimCheck, InsightImplication, MarketBrief, ScoutRequest, SearchPlanDraft, SkillExtraction, UnsupportedClaim,
)
from scout.tools import AdzunaClient, make_search_jobs_tool
from tests.fakes import NOW, FakeAdzunaSession, FakeLLM, FakeResponse, adzuna_result, bangalore_results, scripted_llm


def build(llm, session):
    tool = make_search_jobs_tool(lambda: AdzunaClient("id", "key", session=session, sleep=lambda s: None))
    nodes = ScoutNodes(llm, tool, now=lambda: NOW)
    return build_graph(llm, tool, nodes=nodes)


def start(graph, thread_id, **request):
    thread = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"request": ScoutRequest(**request).model_dump()}, thread)
    return thread, result


def test_clear_request_runs_to_a_brief_without_pausing():
    results = bangalore_results(60)
    session = FakeAdzunaSession({"data analyst": results[:40], "business data analyst": results[30:]})
    graph = build(scripted_llm(), session)
    thread, result = start(graph, "clear", role="Data Analyst", location="Bangalore")

    assert "__interrupt__" not in result
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.postings_fetched == 70          # 40 + 30 returned
    assert brief.run_notes.duplicates_removed == 10        # overlap between the two title searches
    assert brief.run_notes.postings_analysed == 60
    assert brief.hiring_outlook.label == "Competitive"
    assert (brief.hiring_outlook.votes_for, brief.hiring_outlook.votes_total) == (config.JUDGEMENT_VOTES, config.JUDGEMENT_VOTES)
    assert any("found none unsupported" in a for a in brief.run_notes.assumptions)

    pay = next(i for i in brief.insights if i.id == "pay_range")
    assert "INR" in pay.statement and pay.posting_count == 20   # every 3rd posting discloses pay
    skills = {s.name: s.postings for s in brief.recommendations.top_skills}
    assert skills["SQL"] == 60
    assert skills["PostgreSQL"] == 30                     # "Postgres" and "PostgreSQL" merged
    assert "Kubernetes" not in skills                     # invented by the fake model, dropped by grounding
    assert any("do not appear in the posting text" in a for a in brief.run_notes.assumptions)
    assert brief.recommendations.salary_band.currency == "INR"
    assert "# Talent market brief: Data Analyst, Bangalore" in result["brief_markdown"]


def test_ambiguous_request_pauses_then_resumes_on_the_same_thread():
    us = [adzuna_result(i, title="Software Engineer", company=f"Co {i}", location="Austin, TX",
                        salary_min=110_000, salary_max=130_000, description="Java, AWS and SQL.") for i in range(40)]
    session = FakeAdzunaSession({"software engineer": us})
    llm = scripted_llm()
    graph = build(llm, session)
    thread, result = start(graph, "ambiguous", role="Engineer", location="Texas")

    # 1. Paused at the clarify node with 1-3 questions; nothing fetched yet.
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert 1 <= len(payload["questions"]) <= 3
    assert graph.get_state(thread).next == ("clarify",)
    assert session.calls == []

    # 2. Resume on the same thread with the answers.
    answers = ["Software", "All of Texas", "Mid-level"]
    final = graph.invoke(Command(resume=answers), thread)

    brief = MarketBrief.model_validate(final["brief"])
    assert brief.role == "Software Engineer"
    assert brief.run_notes.questions_asked == payload["questions"]
    assert [a.answer for a in brief.run_notes.answers] == answers
    assert brief.recommendations.salary_band.currency == "USD"
    assert llm.count("AmbiguityCheck") == 1  # resuming did not re-run the intake LLM call
    assert brief.run_notes.plan_review is None  # the plan-review pause is off unless asked for


def test_both_pauses_clarify_then_plan_review_with_an_edit_on_one_thread():
    us = [adzuna_result(i, title="Software Engineer", company=f"Co {i}", location="Austin, TX",
                        salary_min=110_000, salary_max=130_000, description="Java, AWS and SQL.") for i in range(40)]
    session = FakeAdzunaSession({"software engineer": us})
    llm = scripted_llm()
    graph = build(llm, session)
    thread = {"configurable": {"thread_id": "two-pauses"}}
    request = ScoutRequest(role="Engineer", location="Texas").model_dump()
    first = graph.invoke({"request": request, "review_plan": True}, thread)
    assert first["__interrupt__"][0].value["kind"] == "clarification"

    # Pause 2: the plan is shown before any Adzuna call.
    second = graph.invoke(Command(resume=["Software", "All of Texas", "Mid-level"]), thread)
    payload = second["__interrupt__"][0].value
    assert payload["kind"] == "plan_review" and graph.get_state(thread).next == ("review_plan",)
    assert payload["plan"]["title_variants"] == ["Software Engineer", "Software Developer"]
    assert session.calls == []                                   # nothing spent before the user approved

    # The user drops one title; only the remaining title is searched.
    final = graph.invoke(Command(resume={"title_variants": ["Software Engineer"]}), thread)
    brief = MarketBrief.model_validate(final["brief"])
    assert [q.title for q in brief.run_notes.queries] == ["Software Engineer"]
    assert len(session.calls) == 1
    assert brief.run_notes.plan_review.startswith("Search plan edited by the user")
    assert "Search plan review: Search plan edited" in final["brief_markdown"]
    assumptions = brief.run_notes.assumptions
    proposed = next(i for i, a in enumerate(assumptions) if a.startswith("Search plan: titles"))
    as_run = next(i for i, a in enumerate(assumptions) if a.startswith("Search plan as run"))
    assert proposed < as_run and "['Software Engineer']" in assumptions[as_run]   # proposed plan, then the one that ran
    assert llm.count("SearchPlanDraft") == 1                     # resuming did not re-plan


def test_too_few_postings_broadens_twice_then_continues_with_a_note():
    session = FakeAdzunaSession(default=bangalore_results(5))
    llm = scripted_llm()
    graph = build(llm, session)
    _, result = start(graph, "thin", role="Data Analyst", location="Bangalore")

    assert result["broaden_attempts"] == config.MAX_BROADEN_ATTEMPTS
    assert llm.count("BroadenSuggestion") == 2
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.broaden_attempts == 2
    assert any("Only 5 unique postings after 2 broadening" in w for w in brief.run_notes.warnings)
    assert any(q.where == "" for q in brief.run_notes.queries)   # attempt 2 searched the whole country
    assert any(q.max_days_old == 90 for q in brief.run_notes.queries)
    # The model that suggests broader titles sees what each search returned (the tool results).
    first_broaden_prompt = next(user for name, user in llm.calls if name == "BroadenSuggestion")
    assert "Search results so far:" in first_broaden_prompt
    assert "'Data Analyst' in Bangalore, last 30 days: 5 postings" in first_broaden_prompt


def test_rejected_api_key_stops_fetching_but_still_returns_a_brief():
    session = FakeAdzunaSession(script=[FakeResponse(401)])
    llm = scripted_llm()
    graph = build(llm, session)
    _, result = start(graph, "fatal", role="Data Analyst", location="Bangalore")

    assert len(session.calls) == 1                 # no retries, no further queries, no broadening
    assert llm.count("BroadenSuggestion") == 0
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.hiring_outlook is None and brief.insights == []
    assert any("rejected the credentials" in w for w in brief.run_notes.warnings)


def test_more_than_200_postings_are_analysed_in_batches():
    session = FakeAdzunaSession({
        "data analyst": bangalore_results(100),
        "business data analyst": bangalore_results(100, start=100),
        "reporting analyst": bangalore_results(50, start=200),
    })
    plan = SearchPlanDraft(title_variants=["Data Analyst", "Business Data Analyst", "Reporting Analyst"], country="in",
                           where="Bangalore", max_days_old=30, target_count=300, rationale="wide")
    llm = scripted_llm({SearchPlanDraft: plan})
    graph = build(llm, session)
    _, result = start(graph, "big", role="Data Analyst", location="Bangalore")

    assert result["metrics"]["demand"]["total_postings"] == 250
    assert result["metrics"]["batches"] == 3
    assert any("3 batches" in n for n in result["notes"])
    # Skill extraction never sends more than LLM_EXTRACTION_CHUNK postings in one prompt.
    skill_prompts = [user for name, user in llm.calls if name == "SkillExtraction"]
    assert all(p.count("posting_id:") <= config.LLM_EXTRACTION_CHUNK for p in skill_prompts)


def test_skill_extraction_fans_out_in_parallel_with_send():
    import threading
    import time

    from tests.fakes import _skills

    lock, active, peak = threading.Lock(), [0], [0]

    def slow_skills(user):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)                       # long enough for parallel branches to overlap
        with lock:
            active[0] -= 1
        return _skills(user)

    session = FakeAdzunaSession({"data analyst": bangalore_results(100)})
    llm = scripted_llm({SkillExtraction: slow_skills})
    graph = build(llm, session)
    thread, result = start(graph, "parallel", role="Data Analyst", location="Bangalore")

    assert llm.count("SkillExtraction") == 4              # 100 postings / chunks of 25
    assert peak[0] > 1                                    # the Send branches really ran at the same time
    assert len(result["skill_results"]) == 4
    assert any("run in parallel (LangGraph Send)" in n for n in result["notes"])
    skills = {s["name"]: s["postings"] for s in result["metrics"]["skills"]["top_skills"]}
    assert skills["SQL"] == 100                           # every chunk's result was merged


def test_every_llm_call_failing_still_produces_a_brief_with_fallbacks():
    session = FakeAdzunaSession(default=bangalore_results(40))
    graph = build(FakeLLM(), session)   # no scripted answers: every LLM call raises LLMError
    _, result = start(graph, "fallback", role="Data Analyst", location="Bangalore")

    brief = MarketBrief.model_validate(result["brief"])
    assert brief.run_notes.postings_analysed == 40
    assert brief.hiring_outlook.label == "Competitive"
    assert any("fallback" in a.lower() for a in brief.run_notes.assumptions)
    assert any("keyword matching" in w for w in brief.run_notes.warnings)
    skills = {s.name for s in brief.recommendations.top_skills}
    assert {"SQL", "Power BI"} <= skills


@pytest.mark.parametrize("bad_number_summary", ["Pay is around INR 1.2 million.", "Demand grew 340% this year."])
def test_judgement_with_made_up_numbers_is_rejected_and_falls_back(bad_number_summary):
    def judgement(user):
        return BriefJudgement(summary=bad_number_summary, recommended_title="Data Analyst", title_rationale="r",
                              implications=[], outlook_label="Hard to fill", outlook_reason="Scarce.")

    session = FakeAdzunaSession(default=bangalore_results(40))
    graph = build(scripted_llm({BriefJudgement: judgement}), session)
    _, result = start(graph, "grounding", role="Data Analyst", location="Bangalore")

    brief = MarketBrief.model_validate(result["brief"])
    assert bad_number_summary not in brief.summary
    assert any("do not appear in FACTS" in w for w in brief.run_notes.warnings)


# --- judgement: self-consistency vote and claim check ---------------------------
def judgement_with(label="Competitive", summary="Demand is steady and employers compete on pay and speed."):
    return BriefJudgement(summary=summary, recommended_title="Data Analyst", title_rationale="Most used.",
                          implications=[InsightImplication(insight_id="demand_volume", implication="A healthy market.")],
                          outlook_label=label, outlook_reason="Many employers.")


def test_the_outlook_is_the_majority_of_independent_draws():
    import itertools
    import threading
    labels, lock = itertools.cycle(["Favourable", "Competitive", "Competitive"]), threading.Lock()

    def judgement(user):
        with lock:
            return judgement_with(next(labels))

    session = FakeAdzunaSession(default=bangalore_results(40))
    llm = scripted_llm({BriefJudgement: judgement})
    _, result = start(build(llm, session), "votes", role="Data Analyst", location="Bangalore")
    brief = MarketBrief.model_validate(result["brief"])
    assert llm.count("BriefJudgement") == 3
    assert brief.hiring_outlook.label == "Competitive"
    assert (brief.hiring_outlook.votes_for, brief.hiring_outlook.votes_total) == (2, 3)
    assert any("majority label (Competitive 2, Favourable 1)" in a for a in brief.run_notes.assumptions)
    assert "**Competitive** (2 of 3 independent model runs chose this label)" in result["brief_markdown"]


def test_an_unsupported_claim_is_sent_back_and_the_rewrite_is_used():
    def judgement(user):
        if "REVIEW OF YOUR PREVIOUS DRAFT" in user:
            assert 'Keep outlook_label "Competitive"' in user
            return judgement_with(summary="Demand is broad and pay disclosure is rare.")
        return judgement_with(summary="Pay is well above the state average.")

    def check(user):
        draft = user.split("DRAFT TO CHECK:", 1)[1]
        if "state average" in draft:
            return ClaimCheck(unsupported=[UnsupportedClaim(text="well above the state average", reason="FACTS hold no state benchmark.")])
        return ClaimCheck()

    session = FakeAdzunaSession(default=bangalore_results(40))
    llm = scripted_llm({BriefJudgement: judgement, ClaimCheck: check})
    _, result = start(build(llm, session), "claims", role="Data Analyst", location="Bangalore")
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.summary == "Demand is broad and pay disclosure is rare."
    assert any('"well above the state average"' in a and "rewritten" in a for a in brief.run_notes.assumptions)
    assert not any("Still flagged" in w for w in brief.run_notes.warnings)
    assert llm.count("ClaimCheck") == 2                      # the draft, then the rewrite


def test_a_claim_still_flagged_after_the_rewrite_loses_its_sentence():
    def judgement(user):
        return judgement_with(summary="Demand is steady. Pay is well above the state average.")

    def check(user):
        return ClaimCheck(unsupported=[UnsupportedClaim(text="well above the state average", reason="No benchmark.")])

    session = FakeAdzunaSession(default=bangalore_results(40))
    _, result = start(build(scripted_llm({BriefJudgement: judgement, ClaimCheck: check}), session),
                      "cut", role="Data Analyst", location="Bangalore")
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.summary == "Demand is steady."
    assert any(a.startswith("Removed because the check still flagged them") for a in brief.run_notes.assumptions)
    assert not any("Still flagged" in w for w in brief.run_notes.warnings)


def test_a_worse_rewrite_keeps_the_draft_minus_its_flagged_sentence():
    def judgement(user):
        if "REVIEW OF YOUR PREVIOUS DRAFT" in user:
            return judgement_with(summary="Demand doubled since last year. Pay beats the national average.")
        return judgement_with(summary="Demand is steady. Pay is well above the state average.")

    def check(user):
        draft = user.split("DRAFT TO CHECK:", 1)[1]
        phrases = [p for p in ("well above the state average", "doubled since last year", "beats the national average") if p in draft]
        return ClaimCheck(unsupported=[UnsupportedClaim(text=p, reason="Not in FACTS.") for p in phrases])

    session = FakeAdzunaSession(default=bangalore_results(40))
    _, result = start(build(scripted_llm({BriefJudgement: judgement, ClaimCheck: check}), session),
                      "worse", role="Data Analyst", location="Bangalore")
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.summary == "Demand is steady."
    assert any("first draft was kept" in a for a in brief.run_notes.assumptions)


def test_a_checker_that_misquotes_the_draft_counts_as_unavailable():
    invented = ClaimCheck(unsupported=[UnsupportedClaim(text="words the draft never used", reason="x")])
    session = FakeAdzunaSession(default=bangalore_results(40))
    llm = scripted_llm({ClaimCheck: invented})
    _, result = start(build(llm, session), "misquote", role="Data Analyst", location="Bangalore")
    brief = MarketBrief.model_validate(result["brief"])
    assert brief.summary == "Demand is steady and employers compete on pay and speed."   # the draft stands
    assert any("claim check" in w and "unavailable" in w for w in brief.run_notes.warnings)
