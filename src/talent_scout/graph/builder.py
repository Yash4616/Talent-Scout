"""Assemble the StateGraph. Read top to bottom, this file is the agent's control flow."""

from __future__ import annotations

import sqlite3
from enum import Enum
from pathlib import Path

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import RetryPolicy
from pydantic import BaseModel

from talent_scout.graph import routing as r
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes import analysis, brief, fetch, intake, plan, process
from talent_scout.graph.state import ScoutState
from talent_scout.schemas import analysis as analysis_schemas
from talent_scout.schemas import brief as brief_schemas
from talent_scout.schemas import common, posting, request, stats
from talent_scout.schemas import plan as plan_schemas

# Node-level retries only for transient network faults; LLM and Adzuna errors are already
# handled (with fallbacks) inside the router and the client.
NETWORK_RETRY = RetryPolicy(max_attempts=2, retry_on=(httpx.TransportError, ConnectionError))


def build_graph(checkpointer: BaseCheckpointSaver | None = None, store: BaseStore | None = None):
    g = StateGraph(ScoutState, context_schema=ScoutContext)

    # 1. memory + intake + clarification (HITL #1)
    g.add_node("load_prefs", intake.load_prefs)
    g.add_node("intake", intake.intake)
    g.add_node("assess_clarity", intake.assess_clarity)
    g.add_node("clarify", intake.clarify)  # interrupt()
    g.add_node("incorporate_answers", intake.incorporate_answers)
    g.add_node("assume_defaults", intake.assume_defaults)
    g.add_node("resolve_request", intake.resolve_request)
    # 2. plan (HITL #2)
    g.add_node("plan_search", plan.plan_search)
    g.add_node("review_plan", plan.review_plan)  # interrupt()
    # 3. fetch: tool-calling loop + broaden loop
    g.add_node("fetch_agent", fetch.fetch_agent)
    g.add_node("run_tools", fetch.run_tools, retry_policy=NETWORK_RETRY)
    g.add_node("fetch_direct", fetch.fetch_direct, retry_policy=NETWORK_RETRY)
    g.add_node("process_postings", process.process_postings)
    g.add_node("broaden_search", plan.broaden_search)
    # 4. analysis: Send fan-out, then deterministic stats
    g.add_node("prepare_analysis", analysis.prepare_analysis)
    g.add_node("analyse_batch", analysis.analyse_batch, retry_policy=NETWORK_RETRY)
    g.add_node("canonicalize_skills", analysis.canonicalize_skills)
    g.add_node("compute_stats", analysis.compute_stats)
    g.add_node("build_insights", analysis.build_insights)
    # 5. brief: write -> validate -> (retry | template) -> finalize
    g.add_node("write_brief", brief.write_brief)
    g.add_node("validate_brief", brief.validate_brief)
    g.add_node("template_brief", brief.template_brief)
    g.add_node("finalize", brief.finalize)
    g.add_node("save_prefs", intake.save_prefs)

    g.add_edge(START, "load_prefs")
    g.add_edge("load_prefs", "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", r.route_after_assessment)  # DECISION: clear?
    g.add_edge("clarify", "incorporate_answers")
    g.add_edge("incorporate_answers", "assess_clarity")
    g.add_edge("assume_defaults", "resolve_request")
    g.add_conditional_edges("resolve_request", r.route_after_resolve)
    g.add_conditional_edges("plan_search", r.route_after_plan)
    g.add_conditional_edges("review_plan", r.route_after_review)
    g.add_conditional_edges("fetch_agent", r.route_after_agent)
    g.add_conditional_edges("run_tools", r.route_after_tools)
    g.add_edge("fetch_direct", "process_postings")
    g.add_conditional_edges("process_postings", r.route_enough_postings)  # DECISION: enough?
    g.add_edge("broaden_search", "fetch_agent")
    g.add_conditional_edges(
        "prepare_analysis", analysis.fan_out_batches, ["analyse_batch", "canonicalize_skills"]
    )
    g.add_edge("analyse_batch", "canonicalize_skills")  # fan-in
    g.add_edge("canonicalize_skills", "compute_stats")
    g.add_edge("compute_stats", "build_insights")
    g.add_edge("build_insights", "write_brief")
    g.add_edge("write_brief", "validate_brief")
    g.add_conditional_edges("validate_brief", r.route_after_validation)
    g.add_edge("template_brief", "finalize")
    g.add_edge("finalize", "save_prefs")
    g.add_edge("save_prefs", END)

    return g.compile(checkpointer=checkpointer, store=store)


def checkpoint_serde() -> JsonPlusSerializer:
    """Checkpoint serializer with an explicit allowlist of this project's types.

    LangGraph is moving to blocking unregistered types on deserialisation (a checkpoint is data
    that could be tampered with). Every Pydantic model and enum in talent_scout.schemas is
    registered automatically, so a new schema can't be forgotten.
    """
    allowed: list[type] = []
    for mod in (common, request, plan_schemas, posting, analysis_schemas, stats, brief_schemas):
        for obj in vars(mod).values():
            if (
                isinstance(obj, type)
                and obj.__module__ == mod.__name__
                and issubclass(obj, BaseModel | Enum)
            ):
                allowed.append(obj)
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def memory_persistence():
    """In-process checkpointer and Store (tests and the CLI's default)."""
    return InMemorySaver(serde=checkpoint_serde()), InMemoryStore()


def sqlite_persistence(checkpoint_db: str, store_db: str):
    """Durable checkpointer (resume after a restart or page refresh) and long-term Store."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.store.sqlite import SqliteStore

    for path in (checkpoint_db, store_db):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(
        sqlite3.connect(checkpoint_db, check_same_thread=False), serde=checkpoint_serde()
    )
    saver.setup()
    # SqliteStore manages its own transactions, so the connection must be in autocommit mode
    store = SqliteStore(sqlite3.connect(store_db, check_same_thread=False, isolation_level=None))
    store.setup()
    return saver, store
