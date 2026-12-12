"""The tool-calling fetch loop.

fetch_agent  -> the model (with `search_jobs` bound) decides what to search next, or stops
run_tools    -> executes the requested calls. Full postings go into typed state; the model
                gets a one-line summary plus running progress toward the target.
fetch_direct -> deterministic fallback if the model is unreachable or makes no tool call,
                so a lazy or failed model can't silently produce an empty brief.

A custom executor is used instead of the prebuilt ToolNode because ToolNode would keep each
call's postings inside the message history (and the checkpoint) and send them back to the model
on every turn. Here they go straight into `postings`.
"""

from __future__ import annotations

import math

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime

from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import LLMUnavailableError
from talent_scout.prompts.search import fetch_messages
from talent_scout.schemas.posting import FetchAttempt, Posting
from talent_scout.tools.adzuna import SearchResult, make_search_jobs_tool


def _attempt(state: ScoutState, result: SearchResult, source: str) -> FetchAttempt:
    plan = state["plan"]
    return FetchAttempt(
        round=state.get("broaden_count", 0),
        source=source,
        what=result.what,
        where=plan.where,
        country_code=plan.country_code,
        max_days_old=plan.max_days_old,
        distance_km=plan.distance_km,
        pages_fetched=result.pages_fetched,
        returned=len(result.postings),
        total_available=result.total_available,
        error=result.error,
    )


def fetch_agent(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan = state["plan"]
    history = list(state.get("messages") or [])
    new_msgs = []
    if not history:  # first turn of this round
        new_msgs = fetch_messages(
            plan, state.get("broaden_count", 0), len(state.get("postings") or {})
        )
        history = new_msgs
    tool = make_search_jobs_tool(runtime.context.jobs, plan)
    try:
        ai, label = runtime.context.llm.with_tools(history, [tool])
    except LLMUnavailableError as exc:
        return {
            "messages": new_msgs,
            "llm_fetch_failed": True,
            "warnings": [f"Tool-calling model unavailable; executed the plan directly ({exc})"],
        }
    return {"messages": [*new_msgs, ai], "models_used": [label]}


def run_tools(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan = state["plan"]
    ai = state["messages"][-1]
    assert isinstance(ai, AIMessage)
    budget = T.MAX_TOOL_CALLS_PER_ROUND - state.get("tool_calls_this_round", 0)
    tool = make_search_jobs_tool(runtime.context.jobs, plan)
    seen = set(state.get("postings") or {})
    new_postings: dict[str, Posting] = {}
    replies, attempts = [], []

    for i, call in enumerate(ai.tool_calls):
        if i >= budget:  # every tool call needs a reply, or the conversation is invalid
            replies.append(
                ToolMessage(
                    "SKIPPED: tool-call limit for this round reached.",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
            )
            continue
        if call["name"] != tool.name:
            replies.append(
                ToolMessage(
                    f"ERROR: unknown tool {call['name']}.",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
            )
            continue
        try:
            msg = tool.invoke(call)
        except Exception as exc:  # invalid arguments from the model: report back, don't crash
            replies.append(
                ToolMessage(
                    f"ERROR: invalid arguments: {str(exc)[:200]}",
                    tool_call_id=call["id"],
                    name=call["name"],
                    status="error",
                )
            )
            continue
        result = getattr(msg, "artifact", None)
        if not isinstance(result, SearchResult):
            replies.append(
                ToolMessage(
                    "ERROR: search returned no result.",
                    tool_call_id=call["id"],
                    name=tool.name,
                    status="error",
                )
            )
            continue
        fresh = [p for p in result.postings if p.id not in seen and p.id not in new_postings]
        new_postings.update({p.id: p for p in fresh})
        attempts.append(_attempt(state, result, "agent"))
        total = len(seen) + len(new_postings)
        replies.append(
            ToolMessage(
                f"{msg.content} New unique postings: {len(fresh)}. "
                f"Total unique so far: {total} (target {plan.target_postings}).",
                tool_call_id=call["id"],
                name=tool.name,
            )
        )
    return {
        "messages": replies,
        "postings": new_postings,
        "fetch_log": attempts,
        "tool_calls_this_round": state.get("tool_calls_this_round", 0)
        + min(len(ai.tool_calls), max(budget, 0)),
    }


def fetch_direct(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan = state["plan"]
    seen = set(state.get("postings") or {})
    per_variant = min(200, max(50, math.ceil(plan.target_postings / len(plan.title_variants))))
    new_postings: dict[str, Posting] = {}
    attempts = []
    for variant in plan.title_variants:
        if len(seen) + len(new_postings) >= plan.target_postings:
            break
        result = runtime.context.jobs.search(
            country=plan.country_code,
            what=variant,
            where=plan.where,
            max_days_old=plan.max_days_old,
            distance_km=plan.distance_km,
            max_results=per_variant,
        )
        attempts.append(_attempt(state, result, "direct"))
        new_postings.update({p.id: p for p in result.postings if p.id not in seen})
    warning = (
        []
        if state.get("llm_fetch_failed")
        else [
            "The model ended the fetch round without calling the search tool; "
            "the plan was executed directly."
        ]
    )
    return {"postings": new_postings, "fetch_log": attempts, "warnings": warning}
