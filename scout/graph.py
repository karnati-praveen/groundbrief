"""Builds the LangGraph StateGraph: nodes, the two conditional edges, and the checkpointer.

    START -> intake --(route_after_intake)--> clarify -> plan
                    \\-------------------------------> plan
    plan --(route_after_plan)--> review_plan -> fetch           (optional second pause)
         \\-------------------------------------> fetch
    fetch --(route_after_fetch)--> broaden -> fetch   (at most twice)
          \\--(Send x N, parallel)--> extract_skills -> analyse -> brief -> END

The routing functions are plain functions of the state, so they are unit-tested
directly (tests/test_routing.py) without running the graph.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from . import config
from .analysis import chunk
from .llm import LLMClient
from .nodes import ScoutNodes
from .state import ScoutState, SkillTask


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan"]:
    """Conditional edge 1: pause for clarification only if the request is ambiguous
    and we have not asked yet (one round of questions at most)."""
    ambiguity = state.get("ambiguity") or {}
    if ambiguity.get("is_ambiguous") and ambiguity.get("questions") and not state.get("clarifications"):
        return "clarify"
    return "plan"


def route_after_plan(state: ScoutState) -> Literal["review_plan", "fetch"]:
    """Conditional edge 3 (optional second pause): show the plan to the user before
    any Adzuna call, if the caller asked for it and there is a plan to show."""
    if state.get("review_plan") and state.get("plan") and not state.get("fatal_error"):
        return "review_plan"
    return "fetch"


def route_after_fetch(state: ScoutState) -> Literal["broaden", "analyse"]:
    """Conditional edge 2: broaden and refetch while there are too few postings,
    at most MAX_BROADEN_ATTEMPTS times. A fatal error (e.g. rejected API key)
    or a spent Adzuna call budget goes straight to analysis, because refetching
    cannot bring in new data."""
    if state.get("fatal_error"):
        return "analyse"
    if state.get("adzuna_budget_spent"):
        return "analyse"  # fetch already recorded the "not broadening" warning
    if len(state.get("postings", [])) >= config.MIN_POSTINGS:
        return "analyse"
    if state.get("broaden_attempts", 0) >= config.MAX_BROADEN_ATTEMPTS:
        return "analyse"  # the analyse node records the "still too few" warning
    return "broaden"


def fan_out_after_fetch(state: ScoutState) -> str | list[Send]:
    """What the graph does with route_after_fetch's decision.

    "broaden" -> the broaden node. "analyse" -> one Send("extract_skills") per
    chunk of at most LLM_EXTRACTION_CHUNK postings. LangGraph runs those
    branches in parallel (the map step) and then runs `analyse` once, after all
    of them (the reduce step). No postings -> straight to analyse.
    """
    if route_after_fetch(state) == "broaden":
        return "broaden"
    postings = state.get("postings", [])
    if not postings:
        return "analyse"
    parts = chunk(postings, config.LLM_EXTRACTION_CHUNK)
    return [Send("extract_skills", SkillTask(chunk_index=i, chunk_postings=part)) for i, part in enumerate(parts)]


def build_graph(
    llm: LLMClient,
    search_tool: BaseTool,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    nodes: ScoutNodes | None = None,
):
    """Compile the agent.

    checkpointer: required for interrupt()/resume. MemorySaver keeps each run's
      checkpoints in this process, keyed by thread_id (short-term memory).
    store: long-term memory across runs and threads, keyed by user (memory.py).
      The CLI passes a PreferenceStore saved to disk; the default is in-memory.
    """
    nodes = nodes or ScoutNodes(llm, search_tool)
    builder = StateGraph(ScoutState)
    builder.add_node("intake", nodes.intake)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("plan", nodes.plan)
    builder.add_node("review_plan", nodes.review_plan)
    builder.add_node("fetch", nodes.fetch)
    builder.add_node("broaden", nodes.broaden)
    builder.add_node("extract_skills", nodes.extract_skills)
    builder.add_node("analyse", nodes.analyse)
    builder.add_node("brief", nodes.brief)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake, {"clarify": "clarify", "plan": "plan"})
    builder.add_edge("clarify", "plan")
    builder.add_conditional_edges("plan", route_after_plan, {"review_plan": "review_plan", "fetch": "fetch"})
    builder.add_edge("review_plan", "fetch")
    builder.add_conditional_edges("fetch", fan_out_after_fetch, ["broaden", "extract_skills", "analyse"])
    builder.add_edge("broaden", "fetch")
    builder.add_edge("extract_skills", "analyse")   # analyse waits for every parallel branch
    builder.add_edge("analyse", "brief")
    builder.add_edge("brief", END)
    return builder.compile(checkpointer=checkpointer or MemorySaver(), store=store if store is not None else InMemoryStore())
