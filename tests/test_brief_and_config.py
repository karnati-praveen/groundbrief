"""Number grounding, judgement validation, Markdown rendering, settings and the CLI's key check."""

import pytest

from scout import cli
from scout.analysis import aggregate_batch, finalise_metrics, market_size, ungrounded_numbers
from scout.brief import (
    assemble_brief, build_insights, drop_flagged_sentences, facts_prompt, majority_outlook, recommended_skills, render_markdown, title_candidates, validate_judgement,
)
from scout.config import ConfigError, Settings
from scout.schemas import BriefJudgement, InsightImplication, TitleCount, UnsupportedClaim
from scout.tools import parse_posting
from tests.fakes import NOW, bangalore_results


def metrics_for(n=40):
    postings = [parse_posting(r, "in", "Data Analyst") for r in bangalore_results(n)]
    return finalise_metrics(aggregate_batch(postings, {}, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)


# --- grounding ----------------------------------------------------------------
def test_ungrounded_numbers():
    allowed = {1_200_000.0, 26.0}
    assert ungrounded_numbers("Median pay is INR 1,200,000 and 26% disclose pay.", allowed) == []
    assert ungrounded_numbers("About 1.2 million, up 15%.", allowed) == ["1.2", "15"]
    assert ungrounded_numbers("The top 3 skills matter.", allowed) == []   # small numbers are fine


def test_insights_have_confidence_and_counts_and_facts_contain_their_numbers():
    m = metrics_for()
    insights = build_insights(m, role="Data Analyst", location="Bangalore", days=30)
    ids = [i.id for i in insights]
    assert ids[:3] == ["demand_volume", "demand_recency", "top_employers"] and "pay_range" in ids
    volume = insights[0]
    assert volume.posting_count == 40 and volume.confidence == "Medium" and "40 unique postings" in volume.statement
    pay = next(i for i in insights if i.id == "pay_range")
    assert pay.posting_count == m.pay.postings_with_pay and pay.confidence == "Low"
    prompt = facts_prompt(m, insights, title_candidates(m, ["Data Analyst"]), {"role": "Data Analyst", "location": "Bangalore", "work_mode": "any"})
    assert volume.statement in prompt and "TITLE CANDIDATES:" in prompt


def test_skill_shares_are_taken_over_postings_that_name_a_skill():
    # 10 postings, 4 of whose snippets name skills: SQL in all 4 is 100% of those, not 40%.
    postings = [parse_posting(r, "in", "Data Analyst") for r in bangalore_results(10)]
    skills = {p["id"]: (["SQL", "Python"] if i < 2 else ["SQL"]) for i, p in enumerate(postings[:4])}
    m = finalise_metrics(aggregate_batch(postings, skills, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)
    insight = next(i for i in build_insights(m, role="Data Analyst", location="Bangalore", days=30) if i.id == "top_skills")
    assert insight.statement.startswith("Only 4 of 10 postings name any skill")
    assert "SQL in 4 (100%)" in insight.statement and "Python in 2 (50%)" in insight.statement
    assert insight.posting_count == 4


# --- market size and sampling ---------------------------------------------------
def query(title, total, returned, *, where="Texas", days=30, country="us"):
    return {"title": title, "where": where, "country": country, "max_days_old": days,
            "total_available": total, "returned": returned}


def test_market_size_uses_the_final_settings_and_the_largest_count_per_title():
    queries = [
        query("Software Engineer", 900, 50, days=14),          # before broadening: ignored
        query("Software Engineer", 1264, 50),
        query("software engineer", 1200, 50),                  # same title twice: keep the larger count
        query("Software Developer", 243, 50),
        query("Full Stack Developer", 134, 50),
        query("Data Engineer", 999, 50, where="Ohio"),         # other location: ignored
        {**query("Old record", 5, 5), "total_available": None},  # cached before counts were kept
    ]
    lo, hi, complete, titles = market_size(queries, country="us", where="texas", max_days_old=30)
    assert (lo, hi, complete) == (1264, 1264 + 243 + 134, False)
    assert [(t.title, t.postings) for t in titles] == [("Software Engineer", 1264), ("Software Developer", 243), ("Full Stack Developer", 134)]


def test_market_size_is_complete_when_every_search_returned_everything():
    lo, hi, complete, _ = market_size([query("Data Analyst", 63, 63), query("Reporting Analyst", 34, 34)],
                                      country="us", where="Texas", max_days_old=30)
    assert (lo, hi, complete) == (63, 97, True)
    assert market_size([], country="us", where="Texas", max_days_old=30) == (None, None, True, [])


def sampled_metrics():
    m = metrics_for()
    m.demand.market_total_min, m.demand.market_total_max, m.demand.sample_complete = 1264, 1641, False
    m.searched_title_counts = [TitleCount(title="Data Analyst", postings=1264), TitleCount(title="Business Data Analyst", postings=377)]
    return m


def test_a_sampled_run_reports_the_open_market_and_flags_recency():
    insights = {i.id: i for i in build_insights(sampled_metrics(), role="Data Analyst", location="Bangalore", days=30)}
    volume = insights["demand_volume"].statement
    assert volume.startswith("Adzuna lists 1,264 to 1,641 open postings for Data Analyst in Bangalore")
    assert "can overlap" in volume and "analyses the newest 40 unique postings" in volume
    assert insights["demand_recency"].confidence == "Low"
    assert "not how fresh the whole market is" in insights["demand_recency"].statement
    assert "Adzuna's count of open postings per searched title: Data Analyst 1,264, Business Data Analyst 377." in insights["titles"].statement


def test_a_complete_run_keeps_the_plain_statements():
    m = metrics_for()
    m.demand.market_total_min = m.demand.market_total_max = 40
    insights = {i.id: i for i in build_insights(m, role="Data Analyst", location="Bangalore", days=30)}
    assert insights["demand_volume"].statement.startswith("40 unique postings")
    assert "fetched newest first" not in insights["demand_recency"].statement


def test_title_candidates_keep_the_requested_seniority():
    m = metrics_for()
    m.top_titles = [TitleCount(title="Senior Data Analyst", postings=9), TitleCount(title="Data Analyst II", postings=4),
                    TitleCount(title="Entry Level Data Analyst", postings=3), TitleCount(title="Reporting Analyst", postings=2)]
    plan = ["Data Analyst", "Business Data Analyst"]
    assert title_candidates(m, plan) == ["Data Analyst", "Business Data Analyst", "Reporting Analyst"]
    assert "Senior Data Analyst" in title_candidates(m, plan, "senior")
    assert title_candidates(m, ["Senior Data Analyst"])[0] == "Senior Data Analyst"   # searched titles always stay


def test_facts_prompt_shows_adzuna_counts_for_searched_titles():
    m = sampled_metrics()
    prompt = facts_prompt(m, [], ["Data Analyst", "Reporting Analyst"], {"role": "Data Analyst", "location": "Bangalore", "work_mode": "any"})
    assert "- Data Analyst (Adzuna lists 1,264 open postings with this title)" in prompt
    assert "- Reporting Analyst (search variant)" in prompt


def test_validate_judgement_catches_each_kind_of_problem():
    good = BriefJudgement(summary="Steady demand.", recommended_title="Data Analyst", title_rationale="Most used.",
                          implications=[InsightImplication(insight_id="demand_volume", implication="Healthy pool.")],
                          outlook_label="Competitive", outlook_reason="Many employers.")
    kwargs = dict(allowed_numbers={40.0}, insight_ids={"demand_volume"}, candidates=["Data Analyst"])
    assert validate_judgement(good, **kwargs) == []

    bad = good.model_copy(update={
        "recommended_title": "Chief Data Wizard",
        "summary": "Demand rose 37%.",
        "implications": [InsightImplication(insight_id="nope", implication="x")],
        "outlook_reason": "line one\nline two",
    })
    problems = " | ".join(validate_judgement(bad, **kwargs))
    for expected in ("recommended_title", "unknown insight ids", "do not appear in FACTS", "single line"):
        assert expected in problems


def test_recommended_skills_leave_out_one_off_skills_unless_the_sample_is_thin():
    postings = [parse_posting(r, "in", "Data Analyst") for r in bangalore_results(10)]
    ids = [p["id"] for p in postings]
    skills = {ids[0]: ["SQL", "Python", "Air Emissions"], ids[1]: ["SQL", "Python", "Power BI"], ids[2]: ["SQL", "Power BI"]}
    m = finalise_metrics(aggregate_batch(postings, skills, "INR", NOW), currency="INR", period="annual", as_of=NOW, batches=1)
    assert [k.name for k in recommended_skills(m)] == ["SQL", "Power BI", "Python"]
    thin = finalise_metrics(aggregate_batch(postings, {ids[0]: ["SQL", "Excel"], ids[1]: ["SQL"]}, "INR", NOW),
                            currency="INR", period="annual", as_of=NOW, batches=1)
    assert [k.name for k in recommended_skills(thin)] == ["SQL", "Excel"]


def test_majority_outlook_breaks_ties_by_the_earliest_draw():
    def draw(label, summary):
        return BriefJudgement(summary=summary, recommended_title="Data Analyst", title_rationale="r",
                              implications=[], outlook_label=label, outlook_reason="r")
    chosen, votes = majority_outlook([draw("Favourable", "a"), draw("Competitive", "b"), draw("Competitive", "c")])
    assert (chosen.outlook_label, chosen.summary, votes) == ("Competitive", "b", 2)
    chosen, votes = majority_outlook([draw("Hard to fill", "a"), draw("Favourable", "b")])
    assert (chosen.outlook_label, votes) == ("Hard to fill", 1)


def test_flagged_sentences_are_cut_where_they_can_be():
    j = BriefJudgement(
        summary="Demand is broad. Pay is above the state average! Disclosure is rare.",
        recommended_title="Data Analyst", title_rationale="Beats the national norm.",
        implications=[InsightImplication(insight_id="pay_range", implication="Candidates will hold three offers."),
                      InsightImplication(insight_id="top_skills", implication="Screen for SQL.")],
        outlook_label="Competitive", outlook_reason="Many employers.")
    claims = [UnsupportedClaim(text="above the state  average", reason="no benchmark"),
              UnsupportedClaim(text="will hold three offers", reason="prediction"),
              UnsupportedClaim(text="national norm", reason="no benchmark")]
    cut, removed, kept = drop_flagged_sentences(j, claims)
    assert cut.summary == "Demand is broad. Disclosure is rare."
    assert [i.insight_id for i in cut.implications] == ["top_skills"]
    assert removed == ["Pay is above the state average!", "Candidates will hold three offers."]
    assert [c.text for c in kept] == ["national norm"]             # one-line rationale: reported, not cut
    single = j.model_copy(update={"summary": "Pay is above the state average."})
    _, removed, kept = drop_flagged_sentences(single, claims[:1])
    assert removed == [] and len(kept) == 1                        # never leave an empty summary


def test_sizes_written_in_words_are_refused():
    j = BriefJudgement(summary="Pay is in the mid six figures and over a thousand roles are open.", recommended_title="Data Analyst",
                       title_rationale="Most used.", implications=[], outlook_label="Competitive", outlook_reason="Many employers.")
    problems = validate_judgement(j, allowed_numbers=set(), insight_ids=set(), candidates=["Data Analyst"])
    assert any("six figures" in p and "thousand" in p for p in problems)
    fine = j.model_copy(update={"summary": "Pay is high for the region and demand is broad."})
    assert validate_judgement(fine, allowed_numbers=set(), insight_ids=set(), candidates=["Data Analyst"]) == []


def test_markdown_for_an_empty_run_says_so():
    state = {"request": {"role": "Data Analyst", "location": "Atlantis", "work_mode": "any"}, "warnings": ["No country"]}
    empty = finalise_metrics(aggregate_batch([], {}, "USD", NOW), currency="USD", period="annual", as_of=NOW, batches=0)
    brief = assemble_brief(state=state, metrics=empty, insights=[], judgement=None, model_name="m", generated_at="now")
    md = render_markdown(brief)
    assert "Not assessed" in md and "No country" in md and brief.hiring_outlook is None


# --- settings -----------------------------------------------------------------
def test_missing_keys_are_listed_with_instructions():
    settings = Settings.from_env({}, load_env_file=False)
    assert settings.missing() == ["ADZUNA_APP_ID", "ADZUNA_APP_KEY", "ANTHROPIC_API_KEY"]
    with pytest.raises(ConfigError, match=r"Copy \.env\.example to \.env"):
        settings.require_complete()


def test_placeholders_count_as_missing_and_defaults_apply():
    settings = Settings.from_env({"ADZUNA_APP_ID": "your-app-id", "ADZUNA_APP_KEY": "k", "ANTHROPIC_API_KEY": "<key>"}, load_env_file=False)
    assert settings.missing() == ["ADZUNA_APP_ID", "ANTHROPIC_API_KEY"]
    assert settings.llm_model == "claude-opus-5-5" and settings.refusal_fallback is True


def test_openai_provider_needs_its_own_key_and_a_model():
    settings = Settings.from_env({"LLM_PROVIDER": "openai", "ADZUNA_APP_ID": "a", "ADZUNA_APP_KEY": "b"}, load_env_file=False)
    assert settings.missing() == ["OPENAI_API_KEY", "LLM_MODEL"]


def test_openai_compatible_provider_needs_key_model_and_a_real_base_url():
    base = {"LLM_PROVIDER": "openai_compatible", "ADZUNA_APP_ID": "a", "ADZUNA_APP_KEY": "b"}
    settings = Settings.from_env(base, load_env_file=False)
    assert settings.llm_key_name == "LLM_API_KEY"
    assert settings.missing()[:2] == ["LLM_API_KEY", "LLM_MODEL"] and settings.missing()[2].startswith("LLM_BASE_URL")
    with pytest.raises(ConfigError, match="LLM_BASE_URL and LLM_MODEL"):
        settings.require_complete()

    no_scheme = Settings.from_env({**base, "LLM_API_KEY": "k", "LLM_MODEL": "deepseek-chat", "LLM_BASE_URL": "api.deepseek.com"}, load_env_file=False)
    assert [m for m in no_scheme.missing() if m.startswith("LLM_BASE_URL")]     # never guess the host

    ok = Settings.from_env({**base, "LLM_API_KEY": "k", "LLM_MODEL": "deepseek-chat",
                            "LLM_BASE_URL": "https://api.deepseek.com/", "LLM_TEMPERATURE": "0"}, load_env_file=False)
    assert ok.missing() == [] and ok.llm_base_url == "https://api.deepseek.com" and ok.llm_temperature == 0.0


def test_openai_compatible_model_talks_chat_completions_to_the_given_host():
    pytest.importorskip("langchain_openai")
    from langchain_core.messages import HumanMessage

    from scout.llm import build_llm
    from scout.tools import make_search_jobs_tool

    settings = Settings.from_env({"LLM_PROVIDER": "openai_compatible", "LLM_API_KEY": "k", "LLM_MODEL": "deepseek-chat",
                                  "LLM_BASE_URL": "https://gateway.example/v1", "LLM_TEMPERATURE": "0"}, load_env_file=False)
    chat = build_llm(settings)._chat            # built offline: nothing is sent
    assert chat.openai_api_base == "https://gateway.example/v1"
    assert chat._use_responses_api({}) is False
    payload = chat._get_request_payload([HumanMessage(content="hi")], **chat.bind_tools([make_search_jobs_tool(lambda: None)]).kwargs)
    assert payload["model"] == "deepseek-chat" and payload["temperature"] == 0
    assert "parallel_tool_calls" not in payload
    assert payload["tools"][0]["function"]["name"] == "search_jobs"


def test_cli_fails_clearly_without_keys(monkeypatch, capsys):
    empty = Settings.from_env({}, load_env_file=False)   # ignore any real .env on this machine
    monkeypatch.setattr(cli.Settings, "from_env", classmethod(lambda cls: empty))
    code = cli.run(["--role", "Data Analyst", "--location", "Bangalore"])
    err = capsys.readouterr().err
    assert code == 2
    assert "ADZUNA_APP_ID" in err and "ANTHROPIC_API_KEY" in err


def test_cli_rejects_bad_input(capsys):
    assert cli.run(["--role", "Data Analyst", "--location", "Bangalore", "--currency", "rupees"]) == 2
    assert "currency" in capsys.readouterr().err
