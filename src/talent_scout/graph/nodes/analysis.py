"""Parallel batch analysis (map-reduce with the Send API), then deterministic statistics.

prepare_analysis  -> pick postings, reuse cached extractions, cut the rest into token-budgeted
                     batches (so >200 postings never overflow the context window)
analyse_batch     -> one parallel worker per batch (Send). Every extracted fact must quote the
                     posting verbatim; unverifiable facts are dropped and counted.
canonicalize_skills -> one LLM pass maps skill variants the alias table doesn't know
compute_stats / build_insights -> pure code
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import Send

from talent_scout.analysis.aggregate import compute_market_stats
from talent_scout.analysis.confidence import demand_confidence
from talent_scout.analysis.insights import build_insights as build_insight_list
from talent_scout.analysis.outlook import assess_outlook
from talent_scout.analysis.skills import mentioned_in, skill_key, unknown_skill_strings
from talent_scout.analysis.text import contains_verbatim
from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import BatchTask, ScoutState
from talent_scout.llm.router import StructuredOutputError
from talent_scout.prompts.analysis import (
    EXTRACT_SYSTEM,
    extract_messages,
    skill_canon_messages,
)
from talent_scout.schemas.analysis import BatchExtraction, PostingExtraction, SkillCanonicalMap
from talent_scout.schemas.common import WorkMode
from talent_scout.schemas.posting import Posting

CACHE_NS = "extraction"
# Small batches: each call stays well inside one model's per-minute token budget, so batches run
# side by side (spilling over to the next provider when one is busy) instead of queueing.
MAX_POSTINGS_PER_BATCH = 8  # also bounds output tokens per call


# Cached extractions stay valid until the extraction prompt, its schema or the text limit
# changes. Keyed on those, not on the global prompt version, so rewording the brief prompt does
# not throw away hundreds of paid-for extractions.
EXTRACTION_VERSION = hashlib.sha256(
    f"{EXTRACT_SYSTEM}\n{BatchExtraction.model_json_schema()}\n{T.DESCRIPTION_CHAR_LIMIT}".encode()
).hexdigest()[:12]


def _cache_key(p: Posting) -> str:
    digest = hashlib.sha256(f"{p.title}\n{p.description}".encode()).hexdigest()[:16]
    return f"{EXTRACTION_VERSION}:{p.id}:{digest}"


def _estimate_tokens(p: Posting) -> int:
    return (len(p.title) + min(len(p.description), T.DESCRIPTION_CHAR_LIMIT)) // 4 + 25


def make_batches(postings: list[Posting]) -> list[list[Posting]]:
    batches, current, used = [], [], 0
    for p in postings:
        cost = _estimate_tokens(p)
        if current and (
            used + cost > T.BATCH_TOKEN_BUDGET or len(current) >= MAX_POSTINGS_PER_BATCH
        ):
            batches.append(current)
            current, used = [], 0
        current.append(p)
        used += cost
    if current:
        batches.append(current)
    return batches


def prepare_analysis(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    postings = state.get("postings") or {}
    relevant = [postings[i] for i in state.get("relevant_ids", []) if i in postings]
    relevant.sort(key=lambda p: p.created.timestamp() if p.created else 0, reverse=True)
    warnings = []
    if len(relevant) > T.MAX_ANALYSED_POSTINGS:
        warnings.append(
            f"{len(relevant)} relevant postings found; the {T.MAX_ANALYSED_POSTINGS} "
            "most recent were analysed for skills and pay."
        )
        relevant = relevant[: T.MAX_ANALYSED_POSTINGS]
    cached: dict[str, PostingExtraction] = {}
    todo: list[Posting] = []
    for p in relevant:
        hit = runtime.context.cache.get(CACHE_NS, _cache_key(p))
        if hit:
            cached[p.id] = PostingExtraction.model_validate(hit)
        else:
            todo.append(p)
    batches = make_batches(todo)
    return {
        "analysis_ids": [p.id for p in relevant],
        "extractions": cached,
        "batches": [[p.id for p in b] for b in batches],
        "warnings": warnings,
    }


def fan_out_batches(state: ScoutState) -> list[Send] | str:
    """Conditional edge: one Send per batch, all executed in parallel in the same superstep."""
    postings = state.get("postings") or {}
    sends = [
        Send("analyse_batch", BatchTask(batch_id=i, postings=[postings[pid] for pid in ids]))
        for i, ids in enumerate(state.get("batches") or [])
    ]
    return sends or "canonicalize_skills"


WORK_MODE_WORDS = {
    WorkMode.REMOTE: ("remote", "work from home", "wfh", "home based", "home-based", "anywhere"),
    WorkMode.HYBRID: ("hybrid",),
    WorkMode.ONSITE: (
        "on-site",
        "onsite",
        "on site",
        "in office",
        "in-office",
        "office based",
        "office-based",
        "work from office",
        "wfo",
    ),
}


def _states_work_mode(mode: WorkMode, evidence: str) -> bool:
    text = evidence.lower()
    return any(word in text for word in WORK_MODE_WORDS.get(mode, ()))


def verify(item: PostingExtraction, posting: Posting) -> tuple[PostingExtraction, int]:
    """Drop every extracted fact whose evidence is not a verbatim quote of the posting, or
    whose quote does not actually say what is claimed (skill name, work-mode word)."""
    source = f"{posting.title}\n{posting.description}"
    skills = [
        s
        for s in item.skills
        if contains_verbatim(s.evidence, source) and mentioned_in(s.name, s.evidence)
    ]
    drops = len(item.skills) - len(skills)
    update: dict[str, Any] = {"skills": skills}
    if item.work_mode is not WorkMode.UNKNOWN and not (
        contains_verbatim(item.work_mode_evidence, source)
        and _states_work_mode(item.work_mode, item.work_mode_evidence or "")
    ):
        update.update(work_mode=WorkMode.UNKNOWN, work_mode_evidence=None)
        drops += 1
    if item.salary_text and not contains_verbatim(item.salary_text, source):
        update["salary_text"] = None
        drops += 1
    return item.model_copy(update=update), drops


OUTAGE_PAUSE_S = 8.0  # one pause before retrying a batch that failed only on the network


def _extract(
    postings: list[Posting],
    llm,
    depth: int = 0,
    pause_s: float = OUTAGE_PAUSE_S,
    retried: bool = False,
) -> tuple[list[PostingExtraction], list[str], list[str]]:
    """Returns (extractions, models, failures).

    A batch that failed only because no provider could be reached is retried once after a
    short pause (a live run lost 17 postings to a brief network outage). A batch that failed
    on its content is split in half once (oversized outputs are the usual cause) before being
    reported as failed.
    """
    try:
        res = llm.structured(
            BatchExtraction, extract_messages(postings, T.DESCRIPTION_CHAR_LIMIT), role="extraction"
        )
        return res.value.items, [res.model], []
    except StructuredOutputError as exc:
        if not retried and getattr(exc, "transient", False):
            time.sleep(pause_s)
            return _extract(postings, llm, depth, pause_s, retried=True)
        if depth == 0 and len(postings) >= 4:
            mid = len(postings) // 2
            a = _extract(postings[:mid], llm, 1, pause_s, retried=True)
            b = _extract(postings[mid:], llm, 1, pause_s, retried=True)
            if not a[0] and not b[0]:  # both halves failed: one line, not two
                return [], [], [f"{len(postings)} postings not analysed: {a[2][0][:160]}"]
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]
        return [], [], [f"{len(postings)} postings not analysed: {str(exc)[:160]}"]


def analyse_batch(task: BatchTask, runtime: Runtime[ScoutContext]) -> dict:
    by_id = {p.id: p for p in task["postings"]}
    items, models, failures = _extract(task["postings"], runtime.context.llm)
    out: dict[str, PostingExtraction] = {}
    drops = 0
    for item in items:
        posting = by_id.get(item.posting_id)
        if posting is None or item.posting_id in out:  # unknown or duplicate id from the model
            continue
        verified, n = verify(item, posting)
        drops += n
        out[item.posting_id] = verified
        runtime.context.cache.set(CACHE_NS, _cache_key(posting), verified.model_dump(mode="json"))
    missing = len(by_id) - len(out)
    if missing and not failures:
        failures.append(f"{missing} postings missing from the model's output")
    return {
        "extractions": out,
        "evidence_drops": drops,
        "models_used": models,
        "batch_failures": [f"batch {task['batch_id']}: {f}" for f in failures],
    }


def canonicalize_skills(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    extractions = [
        e
        for i, e in (state.get("extractions") or {}).items()
        if i in set(state.get("analysis_ids") or [])
    ]
    unknown = unknown_skill_strings(extractions)
    if not unknown:
        return {"skill_map": {}}
    mapping: dict[str, str] = {}
    models, warnings = [], []
    for start in range(0, len(unknown), 150):
        chunk = unknown[start : start + 150]
        allowed = {skill_key(s) for s in chunk}
        try:
            res = runtime.context.llm.structured(
                SkillCanonicalMap, skill_canon_messages(chunk), role="extraction"
            )
            models.append(res.model)
            for m in res.value.mappings:
                if skill_key(m.raw) in allowed and m.canonical.strip():
                    mapping[skill_key(m.raw)] = m.canonical.strip()
        except StructuredOutputError as exc:
            warnings.append(
                f"Skill-name merging LLM failed for {len(chunk)} names; counted "
                f"them as written ({exc})."
            )
    return {"skill_map": mapping, "models_used": models, "warnings": warnings}


def compute_stats(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    resolved, plan = state["resolved"], state["plan"]
    postings = state.get("postings") or {}
    relevant = [postings[i] for i in state.get("relevant_ids", []) if i in postings]
    warnings, fx = [], None
    if resolved.report_currency != resolved.local_currency:
        fx = runtime.context.fx_lookup(resolved.local_currency, resolved.report_currency)
        if fx is None:
            warnings.append(
                f"Could not get an exchange rate {resolved.local_currency}->"
                f"{resolved.report_currency}; pay is reported in "
                f"{resolved.local_currency}."
            )
    report_ccy = resolved.report_currency if fx else resolved.local_currency
    # Adzuna's totals only describe the market for searches matching the FINAL scope; earlier
    # (narrower) rounds would understate it. Variants overlap, so take the largest, not the sum.
    reported = [
        a.total_available
        for a in state.get("fetch_log", [])
        if a.total_available
        and not a.error
        and a.where == plan.where
        and a.max_days_old == plan.max_days_old
        and a.distance_km == plan.distance_km
        and a.title_only == plan.title_only
    ]
    stats = compute_market_stats(
        relevant=relevant,
        analysed_ids=state.get("analysis_ids") or [],
        extractions=state.get("extractions") or {},
        skill_map=state.get("skill_map") or {},
        role=resolved.role,
        local_currency=resolved.local_currency,
        report_currency=report_ccy,
        fx=fx,
        window_days=plan.max_days_old,
        raw_count=len(postings),
        reported_total=max(reported) if reported else None,
        now=runtime.context.now(),
    )
    if not state.get("enough_postings"):
        warnings.append(
            f"Only {len(relevant)} relevant postings after {state.get('broaden_count', 0)} "
            f"broadened search(es), below the {T.MIN_RELEVANT_POSTINGS} needed for reliable "
            "figures. Findings are directional."
        )
    return {"stats": stats, "fx": fx, "warnings": warnings}


def build_insights(state: ScoutState) -> dict:
    stats, resolved = state["stats"], state["resolved"]
    conf = demand_confidence(
        stats.demand.relevant_postings,
        bool(state.get("enough_postings")),
        state.get("broaden_count", 0),
    )
    insights = build_insight_list(
        stats, resolved.role, state["plan"].location_label, conf, state.get("relevant_ids", [])
    )
    outlook = assess_outlook(stats, resolved.seniority, state.get("broaden_count", 0), conf[0])
    return {"insights": insights, "outlook": outlook}
