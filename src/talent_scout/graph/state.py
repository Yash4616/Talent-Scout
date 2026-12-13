"""Graph state: one typed schema, grouped by pipeline stage.

Design rules:
- Values are Pydantic models, so every field has a contract and the checkpoint is inspectable.
- Fields written by more than one node, or by parallel workers, have an explicit reducer:
  `operator.add` for logs, a dict merge for postings and extractions. Everything else is
  last-write-wins, written by exactly one node.
- Large data (postings) lives in typed fields, never in `messages`, which only holds the
  short tool-calling conversation of the current fetch round.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.brief import BriefNarrative, MarketBrief
from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.posting import FetchAttempt, Posting
from talent_scout.schemas.request import (
    ClarifyingQuestion,
    HiringRequest,
    QAPair,
    ResolvedRequest,
    UserPrefs,
)
from talent_scout.schemas.stats import FxNote, Insight, MarketStats, OutlookAssessment


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Union of two id-keyed dicts. The right side wins for the same key."""
    return {**(left or {}), **(right or {})}


def keep_first(left: dict | None, right: dict | None) -> dict:
    """Union of postings keyed by Adzuna id; the first copy seen wins (exact-duplicate removal)."""
    merged = dict(left or {})
    for k, v in (right or {}).items():
        merged.setdefault(k, v)
    return merged


class ScoutState(TypedDict, total=False):
    # ---- input -------------------------------------------------------------------------------
    raw_request: str  # the hiring request as typed
    user_id: str  # namespace for long-term memory (LangGraph Store)

    # ---- long-term memory ----------------------------------------------------------------------
    prefs: UserPrefs  # loaded from the Store at start, written back at the end
    review_plan_enabled: bool  # per-run override, else the stored preference

    # ---- intake & clarification (HITL pause #1) -----------------------------------------------
    request: HiringRequest  # what the user stated, updated by their answers
    pending_questions: list[ClarifyingQuestion]  # empty = request is clear
    qa_log: Annotated[list[QAPair], operator.add]  # every question and answer, in order
    clarify_rounds: int  # pauses so far; capped by Thresholds.MAX_CLARIFY_ROUNDS
    resolved: ResolvedRequest  # request mapped onto the jobs API (country, where, currency)
    abort_reason: str | None  # set when the request cannot be researched (unsupported country)

    # ---- search plan (HITL pause #2) ---------------------------------------------------------------
    plan: SearchPlan
    plan_review: str  # how the plan was approved: "approved", "edited: ...", "skipped"
    plan_review_error: str | None  # a rejected edit, shown to the user at the next pause
    cancelled: bool

    # ---- fetch (tool-calling loop + broaden loop) ---------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]  # current round's tool conversation only
    tool_calls_this_round: int  # caps the agent's tool calls per round
    last_tools_new: int  # new unique postings from the latest batch of tool calls
    postings_at_round_start: int  # so a round's target counts only what this round found
    llm_fetch_failed: bool  # the model couldn't drive the tools; the plan runs directly
    postings: Annotated[dict[str, Posting], keep_first]  # every fetched posting, by id
    fetch_log: Annotated[list[FetchAttempt], operator.add]
    broaden_count: int  # broadened searches so far; capped at Thresholds.MAX_BROADENS

    # ---- relevance gate ----------------------------------------------------------------------
    relevant_ids: list[str]
    excluded: dict[str, str]  # posting id -> reason (duplicate, location, title)
    enough_postings: bool

    # ---- analysis (parallel map-reduce via Send) ------------------------------------------------
    analysis_ids: list[str]  # relevant postings selected for analysis
    batches: list[list[str]]  # token-budgeted batches of posting ids
    extractions: Annotated[dict[str, PostingExtraction], merge_dicts]  # fan-in from workers
    batch_failures: Annotated[list[str], operator.add]
    evidence_drops: Annotated[int, operator.add]  # extracted facts rejected by the verbatim check
    skill_map: dict[str, str]  # raw skill key -> canonical (LLM pass over unknown variants)
    fx: FxNote | None
    stats: MarketStats
    insights: list[Insight]
    outlook: OutlookAssessment

    # ---- brief (validation retry loop) ---------------------------------------------------------
    narrative: BriefNarrative | None
    brief_attempts: int
    brief_errors: list[str]
    brief_generation: str  # "llm" | "llm_after_retry" | "template"
    brief: MarketBrief
    brief_markdown: str

    # ---- run notes -----------------------------------------------------------------------------
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    models_used: Annotated[list[str], operator.add]


class BatchTask(TypedDict):
    """Private input for one parallel `analyse_batch` worker (sent via the Send API)."""

    batch_id: int
    postings: list[Posting]
