"""Every routing decision in the graph, as small pure functions of state.

The two decisions the spec requires are `route_after_assessment` (clarify or skip) and
`route_enough_postings` (enough postings, broaden and fetch again, or continue with what we have).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage
from langgraph.graph import END

from talent_scout.config import Thresholds as T
from talent_scout.graph.state import ScoutState


def route_after_assessment(
    state: ScoutState,
) -> Literal["resolve_request", "clarify", "assume_defaults"]:
    if not state.get("pending_questions"):
        return "resolve_request"
    if state.get("clarify_rounds", 0) < T.MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "assume_defaults"


def route_after_resolve(state: ScoutState) -> Literal["plan_search", "__end__"]:
    return END if state.get("abort_reason") else "plan_search"


def route_after_plan(state: ScoutState) -> Literal["review_plan", "fetch_agent"]:
    return "review_plan" if state.get("review_plan_enabled", True) else "fetch_agent"


def route_after_review(state: ScoutState) -> Literal["review_plan", "fetch_agent", "__end__"]:
    if state.get("cancelled"):
        return END
    if state.get("plan_review_error"):
        return "review_plan"  # rejected edit: ask again, showing the error
    return "fetch_agent"


def route_after_agent(
    state: ScoutState,
) -> Literal["run_tools", "fetch_direct", "process_postings"]:
    if state.get("llm_fetch_failed"):
        # the planned searches already ran: keep their results rather than search again
        return "process_postings" if state.get("tool_calls_this_round", 0) else "fetch_direct"
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if (
        isinstance(last, AIMessage)
        and last.tool_calls
        and state.get("tool_calls_this_round", 0) < T.MAX_TOOL_CALLS_PER_ROUND
    ):
        return "run_tools"
    if state.get("tool_calls_this_round", 0) == 0:
        return "fetch_direct"  # the model stopped without searching: don't proceed empty-handed
    return "process_postings"


# Message id of the round's opening turn, written by code (fetch.plan_searches), not the model
PLANNED_TURN_ID = "planned-searches"


def model_has_decided(state: ScoutState) -> bool:
    """True once the model has taken a turn of its own in this fetch round. `messages` holds only
    the current round, and its one code-written turn is the planned searches."""
    return any(
        isinstance(m, AIMessage) and not str(m.id or "").startswith(PLANNED_TURN_ID)
        for m in state.get("messages") or []
    )


def route_after_tools(state: ScoutState) -> Literal["fetch_agent", "process_postings"]:
    """After the planned searches the model always gets a turn: it sees the one-line results and
    decides whether to search more (other phrases, further pages) or stop. After its own
    searches it gets another turn only while another search could still help, which saves a
    model turn (several seconds) whenever the answer is already clear."""
    if state.get("tool_calls_this_round", 0) >= T.MAX_TOOL_CALLS_PER_ROUND:
        return "process_postings"  # no searches left this round, so a model turn could add none
    if not model_has_decided(state):
        return "fetch_agent"  # the model's decision, even when the plan already met the target
    this_round = len(state.get("postings") or {}) - state.get("postings_at_round_start", 0)
    if this_round >= state["plan"].target_postings:
        # target reached by this round's searches (earlier rounds' postings, many of them
        # irrelevant or out of area, must not end a broadened round early)
        return "process_postings"
    if state.get("last_tools_new", 1) == 0 and _all_variants_searched(state):
        return "process_postings"  # the plan is covered and searches stopped adding postings
    return "fetch_agent"


def _all_variants_searched(state: ScoutState) -> bool:
    round_no = state.get("broaden_count", 0)
    searched = {a.what.strip().lower() for a in state.get("fetch_log") or [] if a.round == round_no}
    return all(v.lower() in searched for v in state["plan"].title_variants)


def route_enough_postings(
    state: ScoutState,
) -> Literal["prepare_analysis", "broaden_search", "compute_stats", "__end__"]:
    if state.get("abort_reason"):
        return END  # the jobs API failed on every search: there is nothing to analyse
    if state.get("enough_postings"):
        return "prepare_analysis"
    if state.get("broaden_count", 0) < T.MAX_BROADENS:
        return "broaden_search"
    # retries used up: continue with what we have (the brief says so)
    return "prepare_analysis" if state.get("relevant_ids") else "compute_stats"


def route_after_validation(
    state: ScoutState,
) -> Literal["finalize", "write_brief", "template_brief"]:
    if not state.get("brief_errors"):
        return "finalize"
    if state.get("brief_attempts", 0) < T.MAX_BRIEF_ATTEMPTS:
        return "write_brief"
    return "template_brief"
