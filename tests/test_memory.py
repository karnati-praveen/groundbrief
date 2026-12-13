"""Long-term memory (LangGraph Store): preferences kept across runs, threads and processes."""

from langgraph.store.memory import InMemoryStore

from scout.graph import build_graph
from scout.memory import PreferenceStore, forget_preferences, load_preferences, save_preferences
from scout.nodes import ScoutNodes
from scout.schemas import MarketBrief, ScoutRequest
from scout.tools import AdzunaClient, make_search_jobs_tool
from tests.fakes import NOW, FakeAdzunaSession, bangalore_results, scripted_llm


def graph_with(store):
    session = FakeAdzunaSession({"data analyst": bangalore_results(40)})
    llm = scripted_llm()
    tool = make_search_jobs_tool(lambda: AdzunaClient("id", "key", session=session, sleep=lambda s: None))
    return build_graph(llm, tool, store=store, nodes=ScoutNodes(llm, tool, now=lambda: NOW))


def run(graph, thread_id, user="ana", remember=False, **request):
    config = {"configurable": {"thread_id": thread_id, "user_id": user}}
    state = {"request": ScoutRequest(role="Data Analyst", location="Bangalore", **request).model_dump(),
             "remember_preferences": remember}
    return graph.invoke(state, config)


def test_a_saved_currency_is_used_on_a_later_run_until_overridden():
    store = InMemoryStore()
    graph = graph_with(store)

    first = run(graph, "t1", remember=True, currency="USD", period="monthly")
    assert first["request"]["currency"] == "USD" and first["metrics"]["pay"]["period"] == "monthly"
    assert any(n.startswith("Saved as your defaults for future runs: currency USD, period monthly") for n in first["notes"])

    # A new run on a NEW thread (no shared checkpoint): the store still remembers.
    second = run(graph, "t2")
    assert second["request"]["currency"] == "USD" and second["request"]["period"] == "monthly"
    assert second["metrics"]["pay"]["currency"] == "USD"
    brief = MarketBrief.model_validate(second["brief"])
    assert any("Used your saved defaults from an earlier run" in a for a in brief.run_notes.assumptions)

    # A value given in the request always wins over the saved one.
    third = run(graph, "t3", currency="INR")
    assert third["request"]["currency"] == "INR" and third["request"]["period"] == "monthly"

    # Another user sees nothing of ana's defaults.
    other = run(graph, "t4", user="ben")
    assert other["request"]["currency"] is None and other["request"]["period"] == "annual"
    assert other["metrics"]["pay"]["currency"] == "INR"     # the local currency of the search


def test_nothing_is_saved_unless_asked():
    store = InMemoryStore()
    graph = graph_with(store)
    run(graph, "t1", currency="USD")                          # no remember flag
    assert load_preferences(store, "ana") == {}
    assert run(graph, "t2")["request"]["currency"] is None


def test_preference_store_survives_a_new_process_and_can_forget(tmp_path):
    path = tmp_path / "memory" / "preferences.json"
    save_preferences(PreferenceStore(path), "ana", {"currency": "GBP"})
    reopened = PreferenceStore(path)                          # what the next CLI run does
    assert load_preferences(reopened, "ana") == {"currency": "GBP"}
    forget_preferences(reopened, "ana")
    assert load_preferences(PreferenceStore(path), "ana") == {}


def test_a_damaged_memory_file_starts_empty_instead_of_crashing(tmp_path):
    path = tmp_path / "preferences.json"
    path.write_text("{not json", encoding="utf-8")
    store = PreferenceStore(path)
    assert load_preferences(store, "ana") == {}
    save_preferences(store, "ana", {"period": "hourly"})      # and the file is rewritten cleanly
    assert load_preferences(PreferenceStore(path), "ana") == {"period": "hourly"}


def test_invalid_saved_values_are_ignored_with_a_warning():
    store = InMemoryStore()
    save_preferences(store, "ana", {"currency": "rupees"})    # e.g. a hand-edited file
    result = run(graph_with(store), "t1")
    assert result["request"]["currency"] is None
    assert any("Ignored saved defaults" in w for w in result["warnings"])
