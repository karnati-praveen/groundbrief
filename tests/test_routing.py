"""Routing logic (the two conditional edges) and the planning rules around them."""

from scout import config
from scout.graph import route_after_fetch, route_after_intake, route_after_plan
from scout.planning import (
    apply_plan_review,
    broaden_plan,
    default_tool_calls,
    fallback_plan,
    finalise_plan,
    guess_country,
    heuristic_ambiguity,
    pair_answers,
    resolve_currency,
    sanitize_tool_calls,
    validate_plan_draft,
)
from scout.schemas import ScoutRequest, SearchPlanDraft


def plan(**overrides):
    base = {"title_variants": ["Data Analyst", "Business Data Analyst"], "country": "in", "where": "Bangalore",
            "max_days_old": 30, "target_count": 150, "currency": "INR", "rationale": ""}
    return {**base, **overrides}


# --- conditional edge 1: intake -> clarify | plan ----------------------------
def test_ambiguous_request_routes_to_clarify():
    state = {"ambiguity": {"is_ambiguous": True, "reasons": ["x"], "questions": ["Which discipline?"]}, "clarifications": []}
    assert route_after_intake(state) == "clarify"


def test_clear_request_routes_to_plan():
    assert route_after_intake({"ambiguity": {"is_ambiguous": False, "reasons": [], "questions": []}}) == "plan"


def test_already_clarified_request_does_not_ask_again():
    state = {"ambiguity": {"is_ambiguous": True, "reasons": [], "questions": ["Q?"]},
             "clarifications": [{"question": "Q?", "answer": "A"}]}
    assert route_after_intake(state) == "plan"


# --- conditional edge 3 (optional): plan -> review_plan | fetch --------------
def test_plan_review_happens_only_when_asked_for_and_there_is_a_plan():
    assert route_after_plan({"plan": plan(), "review_plan": True}) == "review_plan"
    assert route_after_plan({"plan": plan()}) == "fetch"                                   # default: no second pause
    assert route_after_plan({"review_plan": True}) == "fetch"                               # planner found no country
    assert route_after_plan({"plan": plan(), "review_plan": True, "fatal_error": "x"}) == "fetch"


def test_plan_review_approval_keeps_the_plan():
    for decision in (None, True, "", "approve", "Yes", {"action": "approve"}):
        new, note = apply_plan_review(plan(), decision)
        assert new == plan() and note == "Search plan approved by the user without changes."


def test_plan_review_edits_are_applied_within_the_same_limits_as_the_model():
    new, note = apply_plan_review(plan(), {"title_variants": "Data Analyst; MIS Analyst", "where": "Karnataka", "max_days_old": 365})
    assert new["title_variants"] == ["Data Analyst", "MIS Analyst"]
    assert new["where"] == "Karnataka" and new["max_days_old"] == 60          # clamped like the planner's output
    assert new["country"] == "in" and new["currency"] == "INR"                 # untouched fields stay
    assert note.startswith("Search plan edited by the user before any search:") and "MIS Analyst" in note
    many, note = apply_plan_review(plan(), {"title_variants": [f"Title {i}" for i in range(9)]})
    assert len(many["title_variants"]) == config.MAX_TITLE_VARIANTS and "one Adzuna call" in note
    same, note = apply_plan_review(plan(), {"title_variants": [], "where": "Bangalore"})   # empty edit keeps titles
    assert same == plan() and "without changes" in note
    whole, _ = apply_plan_review(plan(), {"where": ""})                                    # "" = whole country
    assert whole["where"] == ""
    text_titles, _ = apply_plan_review(plan(), "Data Analyst\nReporting Analyst")         # plain text = titles
    assert text_titles["title_variants"] == ["Data Analyst", "Reporting Analyst"]


# --- conditional edge 2: fetch -> broaden | analyse --------------------------
def test_enough_postings_go_to_analysis():
    assert route_after_fetch({"postings": [{}] * config.MIN_POSTINGS, "broaden_attempts": 0}) == "analyse"


def test_too_few_postings_broaden():
    assert route_after_fetch({"postings": [{}] * 5, "broaden_attempts": 0}) == "broaden"
    assert route_after_fetch({"postings": [{}] * 5, "broaden_attempts": 1}) == "broaden"


def test_broadening_stops_after_two_attempts():
    assert route_after_fetch({"postings": [{}] * 5, "broaden_attempts": config.MAX_BROADEN_ATTEMPTS}) == "analyse"


def test_fatal_error_skips_broadening():
    assert route_after_fetch({"postings": [], "broaden_attempts": 0, "fatal_error": "HTTP 401"}) == "analyse"


# --- rule-based ambiguity -----------------------------------------------------
def test_engineer_texas_is_ambiguous_data_analyst_bangalore_is_not():
    assert heuristic_ambiguity(ScoutRequest(role="Engineer", location="Texas"))
    assert heuristic_ambiguity(ScoutRequest(role="Data Analyst", location="Bangalore")) == []


def test_unmappable_location_is_ambiguous():
    reasons = heuristic_ambiguity(ScoutRequest(role="Data Analyst", location="Worldwide"))
    assert any("single country" in r for r in reasons)


# --- resume values -> question/answer pairs ---------------------------------
QUESTIONS = ["Which discipline?", "Which city?"]


def test_pair_answers_from_list_dict_and_string():
    assert [qa["answer"] for qa in pair_answers(QUESTIONS, ["Software", "Austin"])] == ["Software", "Austin"]
    assert [qa["answer"] for qa in pair_answers(QUESTIONS, {"Which city?": "Austin", "1": "Civil"})] == ["Civil", "Austin"]
    assert [qa["answer"] for qa in pair_answers(QUESTIONS, "Software\nAustin")] == ["Software", "Austin"]
    assert [qa["answer"] for qa in pair_answers(QUESTIONS, "software engineers anywhere in Texas")] == [
        "software engineers anywhere in Texas", "(no answer)"]
    assert [qa["answer"] for qa in pair_answers(QUESTIONS, None)] == ["(no answer)", "(no answer)"]


# --- planning rules -----------------------------------------------------------
def test_plan_validation_rejects_unknown_country():
    draft = SearchPlanDraft(title_variants=["X"], country="xx", where="", max_days_old=30, target_count=100, rationale="")
    assert validate_plan_draft(draft)


def test_finalise_plan_clamps_and_puts_users_role_first():
    request = ScoutRequest(role="Data Analyst", location="Bangalore").model_dump()
    draft = SearchPlanDraft(title_variants=["BI Analyst", "data analyst", "Reporting Analyst"], country="IN",
                            where="Bangalore", max_days_old=365, target_count=5000, rationale="r")
    final, notes = finalise_plan(draft, request)
    assert final["title_variants"] == ["Data Analyst", "BI Analyst", "Reporting Analyst"]
    assert final["country"] == "in" and final["currency"] == "INR"
    assert final["max_days_old"] == 60 and final["target_count"] == config.TARGET_COUNT_MAX
    assert any("clamped" in n for n in notes)


def test_plan_never_has_more_titles_than_the_run_has_calls():
    request = ScoutRequest(role="Data Analyst", location="Bangalore").model_dump()
    draft = SearchPlanDraft(title_variants=["Business Data Analyst", "BI Analyst", "Reporting Analyst", "MIS Analyst",
                                            "Analytics Associate"], country="in", where="Bangalore",
                            max_days_old=30, target_count=150, rationale="r")
    final, notes = finalise_plan(draft, request)
    assert config.MAX_TITLE_VARIANTS == min(5, config.ADZUNA_MAX_CALLS_PER_RUN) == 4
    assert final["title_variants"] == ["Data Analyst", "Business Data Analyst", "BI Analyst", "Reporting Analyst"]
    assert any("dropped 'MIS Analyst', 'Analytics Associate'" in n for n in notes)

    # Broadening respects the same limit: a full plan gets wider dates, not more titles.
    wider, note = broaden_plan(final, 1, ["Data Specialist"])
    assert wider["title_variants"] == final["title_variants"] and wider["max_days_old"] == 60
    assert "added titles" not in note


def test_currency_resolution():
    assert resolve_currency({"currency": None}, "in") == ("INR", None)
    currency, note = resolve_currency({"currency": "USD"}, "in")
    assert currency == "USD" and "static reference rates" in note
    assert resolve_currency({"currency": "JPY"}, "in")[0] == "INR"   # no rate -> local currency


def test_fallback_plan_guesses_country_or_gives_up():
    assert guess_country("Austin, Texas") == "us"
    good, _ = fallback_plan(ScoutRequest(role="Data Analyst", location="Bengaluru").model_dump())
    assert good["country"] == "in"
    bad, notes = fallback_plan(ScoutRequest(role="Data Analyst", location="Atlantis").model_dump())
    assert bad is None and "Atlantis" in notes[0]


def test_broaden_attempt_1_widens_dates_and_adds_titles_attempt_2_drops_city():
    first, note1 = broaden_plan(plan(), 1, ["Reporting Analyst", "data analyst"])
    assert first["max_days_old"] == 60
    assert first["title_variants"] == ["Data Analyst", "Business Data Analyst", "Reporting Analyst"]
    assert first["where"] == "Bangalore" and "Broadening attempt 1" in note1

    second, note2 = broaden_plan(first, 2, [])
    assert second["where"] == "" and second["max_days_old"] == 90
    assert "all of India" in note2


def test_tool_calls_are_forced_onto_the_plan():
    p = plan()
    proposed = [
        {"name": "search_jobs", "args": {"title": "Data Analyst", "country": "us", "where": "Mars", "max_days_old": 999, "max_results": 500}},
        {"name": "search_jobs", "args": {"title": "Astronaut", "country": "in"}},          # not in plan -> dropped
        {"name": "search_jobs", "args": {"title": "data analyst"}},                        # duplicate -> dropped
        {"name": "other_tool", "args": {}},
    ]
    calls = sanitize_tool_calls(proposed, p, already_run=[])
    assert calls == [{"title": "Data Analyst", "country": "in", "where": "Bangalore", "max_days_old": 30, "max_results": 100}]


def test_queries_already_run_are_not_repeated():
    p = plan()
    done = [{"title": "Data Analyst", "where": "Bangalore", "country": "in", "max_days_old": 30, "returned": 10, "error": None}]
    assert [c["title"] for c in default_tool_calls(p, done)] == ["Business Data Analyst"]
