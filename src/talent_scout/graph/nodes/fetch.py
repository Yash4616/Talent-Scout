"""The tool-calling fetch loop.

fetch_agent  -> first turn of a round: every approved title variant is searched (code, no
                model call). Then the model (with `search_jobs` bound) always gets a turn: it
                sees the one-line results and decides whether further searches (other phrases,
                further pages) are worth making, or stops.
run_tools    -> executes the requested calls in parallel. Full postings go into typed state;
                the model gets a one-line summary plus running progress toward the target.
                After the model's own searches, the round ends without another model turn once
                the target is reached or a turn's searches added nothing new
                (routing.route_after_tools). The per-round tool-call cap and the run's time
                limit apply throughout.
fetch_direct -> deterministic fallback if the model is unreachable or makes no tool call,
                so a lazy or failed model can't silently produce an empty brief.

A custom executor is used instead of the prebuilt ToolNode because ToolNode would keep each
call's postings inside the message history (and the checkpoint) and send them back to the model
on every turn. Here they go straight into `postings`.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime

from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.routing import PLANNED_TURN_ID
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import LLMUnavailableError
from talent_scout.prompts.search import fetch_messages
from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.posting import FetchAttempt, Posting
from talent_scout.tools.adzuna import SearchResult, make_search_jobs_tool, search_plan

MAX_PARALLEL_SEARCHES = 4  # Adzuna's own limiter still caps calls per minute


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
        title_only=plan.title_only,
        pages_fetched=result.pages_fetched,
        returned=len(result.postings),
        total_available=result.total_available,
        error=result.error,
    )


def plan_searches(plan: SearchPlan) -> AIMessage:
    """The round's opening move, taken by code: search every approved variant at once.

    The plan was already drafted by the model and approved by the user, so asking the model to
    restate it costs a model turn per variant (Groq's gpt-oss models made one call per turn in
    live runs, even when told to batch them). The model always takes the second turn, with the
    results in front of it: it decides whether more searches are worth making, or stops.
    """
    calls = [
        {
            "name": "search_jobs",
            "id": f"plan{plan.broaden_level}x{i}",  # alphanumeric: some providers require it
            "args": {"what": v, "max_results": 200 if i == 0 else 100},
            "type": "tool_call",
        }
        for i, v in enumerate(plan.title_variants)
    ]
    return AIMessage(
        content="Searching every title in the approved plan.",
        tool_calls=calls,
        id=f"{PLANNED_TURN_ID}-{plan.broaden_level}",  # marks the turn as code's, not the model's
    )


def fetch_agent(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan = state["plan"]
    history = list(state.get("messages") or [])
    if not history:  # first turn of this round: execute the approved plan, no model call
        opening = fetch_messages(
            plan, state.get("broaden_count", 0), len(state.get("postings") or {})
        )
        return {
            "messages": [*opening, plan_searches(plan)],
            "postings_at_round_start": len(state.get("postings") or {}),
        }
    if runtime.context.over_time_limit():
        # no AI message: routing ends the round with the postings already found
        return {
            "warnings": [
                "The run's time limit was reached during the search; the model's decision on "
                "further searches was skipped and the postings already found were used."
            ]
        }
    new_msgs: list = []
    tool = make_search_jobs_tool(runtime.context.jobs, plan)
    try:
        ai, label = runtime.context.llm.with_tools(history, [tool])
    except LLMUnavailableError as exc:
        return {
            "messages": new_msgs,
            "llm_fetch_failed": True,
            "warnings": [
                "Tool-calling model unavailable after the planned searches; continued with the "
                f"postings already found ({exc})"
            ],
        }
    return {"messages": [*new_msgs, ai], "models_used": [label]}


def _error_reply(call: dict, text: str) -> ToolMessage:
    return ToolMessage(text, tool_call_id=call["id"], name=call["name"], status="error")


def _invoke(tool, call: dict) -> ToolMessage | Exception:
    try:
        return tool.invoke(call)
    except Exception as exc:  # invalid arguments from the model: report back, don't crash
        return exc


def run_tools(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Execute this turn's search calls in parallel (they are independent HTTP searches; the
    Adzuna client's rate limiter and cache are thread-safe), then reply in call order."""
    plan = state["plan"]
    ai = state["messages"][-1]
    assert isinstance(ai, AIMessage)
    budget = max(T.MAX_TOOL_CALLS_PER_ROUND - state.get("tool_calls_this_round", 0), 0)
    tool = make_search_jobs_tool(runtime.context.jobs, plan)
    calls = list(ai.tool_calls)
    runnable = [i for i, c in enumerate(calls[:budget]) if c["name"] == tool.name]
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_SEARCHES, max(len(runnable), 1))) as ex:
        results = ex.map(lambda i: _invoke(tool, calls[i]), runnable)
        outcomes = dict(zip(runnable, results, strict=True))

    seen = set(state.get("postings") or {})
    new_postings: dict[str, Posting] = {}
    replies, attempts = [], []
    for i, call in enumerate(
        calls
    ):  # every tool call needs a reply, or the conversation is invalid
        if i >= budget:
            replies.append(_error_reply(call, "SKIPPED: tool-call limit for this round reached."))
            continue
        if call["name"] != tool.name:
            replies.append(_error_reply(call, f"ERROR: unknown tool {call['name']}."))
            continue
        msg = outcomes[i]
        if isinstance(msg, Exception):
            replies.append(_error_reply(call, f"ERROR: invalid arguments: {str(msg)[:200]}"))
            continue
        result = getattr(msg, "artifact", None)
        if not isinstance(result, SearchResult):
            replies.append(_error_reply(call, "ERROR: search returned no result."))
            continue
        fresh = [p for p in result.postings if p.id not in seen and p.id not in new_postings]
        new_postings.update({p.id: p for p in fresh})
        source = "plan" if str(call["id"]).startswith("plan") else "agent"
        attempts.append(_attempt(state, result, source))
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
        "last_tools_new": len(new_postings),
        "tool_calls_this_round": state.get("tool_calls_this_round", 0) + min(len(calls), budget),
    }


def fetch_direct(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Deterministic fallback: search every plan variant (in parallel), no model involved."""
    plan = state["plan"]
    seen = set(state.get("postings") or {})
    per_variant = min(200, max(50, math.ceil(plan.target_postings / len(plan.title_variants))))

    def search(variant: str) -> SearchResult:
        return search_plan(runtime.context.jobs, plan, variant, per_variant)

    variants = plan.title_variants
    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_SEARCHES, len(variants))) as ex:
        results = list(ex.map(search, variants))
    new_postings: dict[str, Posting] = {}
    attempts = []
    for result in results:  # merged in plan order, so the outcome doesn't depend on timing
        attempts.append(_attempt(state, result, "direct"))
        new_postings.update(
            {p.id: p for p in result.postings if p.id not in seen and p.id not in new_postings}
        )
    warning = (
        []
        if state.get("llm_fetch_failed")
        else [
            "The model ended the fetch round without calling the search tool; "
            "the plan was executed directly."
        ]
    )
    return {"postings": new_postings, "fetch_log": attempts, "warnings": warning}
