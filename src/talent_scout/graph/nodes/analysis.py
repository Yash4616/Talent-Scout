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
import re
import time
from collections.abc import Callable
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import Send

from talent_scout.analysis.aggregate import compute_market_stats
from talent_scout.analysis.confidence import demand_confidence
from talent_scout.analysis.insights import build_insights as build_insight_list
from talent_scout.analysis.outlook import assess_outlook
from talent_scout.analysis.skills import (
    bracket_items,
    mentioned_in,
    skill_key,
    unknown_skill_strings,
)
from talent_scout.analysis.text import contains_verbatim
from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import BatchTask, ScoutState
from talent_scout.llm.router import PAST_TIME_LIMIT, StructuredOutputError
from talent_scout.prompts.analysis import (
    EXTRACT_SYSTEM,
    extract_messages,
    skill_canon_messages,
)
from talent_scout.schemas.analysis import (
    BatchExtraction,
    PostingExtraction,
    SkillCanonicalMap,
    SkillMention,
)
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


def sample_postings(postings: list[Posting], size: int) -> list[Posting]:
    """A random sample of `size` postings that is the same on every run over the same postings:
    ordered by a hash of the posting id, which is unrelated to recency, employer or title. The
    same postings are picked again on a re-run, so their cached readings are reused."""
    ranked = sorted(postings, key=lambda p: hashlib.sha256(p.id.encode()).hexdigest())
    chosen = {p.id for p in ranked[:size]}
    return [p for p in postings if p.id in chosen]  # keep the caller's (newest-first) order


def prepare_analysis(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    postings = state.get("postings") or {}
    relevant = [postings[i] for i in state.get("relevant_ids", []) if i in postings]
    relevant.sort(key=lambda p: p.created.timestamp() if p.created else 0, reverse=True)
    warnings: list[str] = []
    assumptions: list[str] = []
    size = runtime.context.analysis_sample_size
    if size and len(relevant) > size:
        total = len(relevant)
        relevant = sample_postings(relevant, size)
        assumptions.append(
            f"A random sample of {size} of the {total} relevant postings was read in depth for "
            f"skills, work mode and pay stated only in the text; skill and work-mode shares are "
            f"of those {size}. Counts, employers, freshness and pay from the jobs API's salary "
            f"fields use all {total}."
        )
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
        "assumptions": assumptions,
    }


def fan_out_batches(state: ScoutState) -> list[Send] | str:
    """Conditional edge: one Send per batch, all executed in parallel in the same superstep."""
    postings = state.get("postings") or {}
    sends = [
        Send("analyse_batch", BatchTask(batch_id=i, postings=[postings[pid] for pid in ids]))
        for i, ids in enumerate(state.get("batches") or [])
    ]
    return sends or "canonicalize_skills"


# Half of Adzuna's countries post in other languages, so the quote check knows their words too;
# with English words only, every German "Homeoffice" or Spanish "teletrabajo" claim was dropped
# as unverified. Home-working words also back a hybrid claim ("2 Tage Homeoffice pro Woche").
_HOME_WORKING = (
    "homeoffice",
    "home office",
    "home-office",
    "mobiles arbeiten",
    "mobile arbeit",
    "télétravail",
    "teletravail",
    "teletrabajo",
    "thuiswerk",
    "lavoro agile",
    "smart working",
    "trabalho remoto",
    "home working",
)
WORK_MODE_WORDS = {
    WorkMode.REMOTE: (
        "remote",
        "work from home",
        "wfh",
        "home based",
        "home-based",
        "anywhere",
        "remoto",
        "remota",
        "à distance",
        "zdaln",
        *_HOME_WORKING,
    ),
    WorkMode.HYBRID: (
        "hybrid",
        "híbrid",
        "hibrid",
        "ibrido",
        "ibrida",
        "hybryd",
        *_HOME_WORKING,
    ),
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
        "vor ort",
        "präsenz",
        "presencial",
        "présentiel",
        "sur site",
        "in sede",
        "op kantoor",
        "op locatie",
        "stacjonarn",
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
    # items the model's own quote lists in brackets after a skill it credited
    have = {skill_key(s.name) for s in skills}
    for s in list(skills):
        for extra in bracket_items(s.name, s.evidence):
            if skill_key(extra) not in have:
                have.add(skill_key(extra))
                skills.append(SkillMention(name=extra, evidence=s.evidence))
    update: dict[str, Any] = {"skills": skills}
    if item.work_mode is not WorkMode.UNKNOWN and not (
        contains_verbatim(item.work_mode_evidence, source)
        and _states_work_mode(item.work_mode, item.work_mode_evidence or "")
    ):
        update.update(work_mode=WorkMode.UNKNOWN, work_mode_evidence=None)
        drops += 1
    # pay text with no figure ("Competitive salary") is not disclosed pay: kept, it would count
    # the posting as disclosing pay (an unparseable figure still counts as disclosed)
    if item.salary_text and not (
        contains_verbatim(item.salary_text, source) and any(c.isdigit() for c in item.salary_text)
    ):
        update["salary_text"] = None
        drops += 1
    return item.model_copy(update=update), drops


def _n_postings(n: int) -> str:
    return f"{n} posting" if n == 1 else f"{n} postings"


OUTAGE_PAUSE_S = 8.0  # one pause before retrying a batch that failed only on the network

# Wording of postings left unanalysed because the run's time limit had passed; the run notes
# total them (time_limit_summary), so keep "<n> " + this text in every such failure line.
TIME_LIMIT_SKIP = "postings not analysed because the run's time limit was reached"
_TIME_LIMIT_SKIP_RE = re.compile(rf"(\d+) {re.escape(TIME_LIMIT_SKIP)}")


def _out_of_time(time_left: Callable[[], float | None] | None, need_s: float = 0.0) -> bool:
    """True when the run's time limit leaves no more than `need_s` seconds."""
    left = time_left() if time_left is not None else None
    return left is not None and left <= need_s


def _extract(
    postings: list[Posting],
    llm,
    depth: int = 0,
    pause_s: float = OUTAGE_PAUSE_S,
    retried: bool = False,
    time_left: Callable[[], float | None] | None = None,
) -> tuple[list[PostingExtraction], list[str], list[str]]:
    """Returns (extractions, models, failures).

    A batch that failed only because no provider could be reached is retried once after a
    short pause (a live run lost 17 postings to a brief network outage). A batch that failed
    on its content is split in half once (oversized outputs are the usual cause) before being
    reported as failed. Neither second try is made once the run's time limit has passed.
    """
    try:
        res = llm.structured(
            BatchExtraction, extract_messages(postings, T.DESCRIPTION_CHAR_LIMIT), role="extraction"
        )
        return res.value.items, [res.model], []
    except StructuredOutputError as exc:
        # Past (or within a second of) the limit, or the router failed fast rather than wait for
        # token budget past it: no retry and no split, and the line counts as a time-limit skip.
        if PAST_TIME_LIMIT in str(exc) or _out_of_time(time_left, 1.0):
            return (
                [],
                [],
                [
                    f"{len(postings)} {TIME_LIMIT_SKIP} (their LLM call failed and was not "
                    f"retried: {str(exc)[:160]})"
                ],
            )
        if (
            not retried
            and getattr(exc, "transient", False)
            and not _out_of_time(time_left, pause_s)
        ):
            time.sleep(pause_s)
            return _extract(postings, llm, depth, pause_s, True, time_left)
        if depth == 0 and len(postings) >= 4:
            mid = len(postings) // 2
            a = _extract(postings[:mid], llm, 1, pause_s, True, time_left)
            b = _extract(postings[mid:], llm, 1, pause_s, True, time_left)
            halves = a[2] + b[2]
            # both halves failed: one line, not two (unless the time limit stopped one: those
            # lines keep their own counts for the run notes' total)
            if (
                not a[0]
                and not b[0]
                and a[2]
                and not any(_TIME_LIMIT_SKIP_RE.search(f) for f in halves)
            ):
                return [], [], [f"{_n_postings(len(postings))} not analysed: {a[2][0][:160]}"]
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]
        return [], [], [f"{_n_postings(len(postings))} not analysed: {str(exc)[:160]}"]


def analyse_batch(task: BatchTask, runtime: Runtime[ScoutContext]) -> dict:
    ctx = runtime.context
    if ctx.over_time_limit():
        # Don't queue behind rate-limited providers past the limit: record the batch as not
        # analysed (finished batches are kept) and let the run go on to a brief.
        return {
            "batch_failures": [
                f"batch {task['batch_id']}: {len(task['postings'])} {TIME_LIMIT_SKIP} "
                "before their analysis started"
            ]
        }
    by_id = {p.id: p for p in task["postings"]}
    items, models, failures = _extract(task["postings"], ctx.llm, time_left=ctx.time_left)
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
        failures.append(f"{_n_postings(missing)} missing from the model's output")
    return {
        "extractions": out,
        "evidence_drops": drops,
        "models_used": models,
        "batch_failures": [f"batch {task['batch_id']}: {f}" for f in failures],
    }


def time_limit_summary(state: ScoutState, runtime: Runtime[ScoutContext]) -> list[str]:
    """One run-notes line totalling the postings whose batches the time limit skipped."""
    skipped = sum(
        int(m.group(1))
        for f in state.get("batch_failures") or []
        if (m := _TIME_LIMIT_SKIP_RE.search(f))
    )
    if not skipped:
        return []
    limit = runtime.context.run_time_limit_s or 0
    return [
        f"{skipped} of {len(state.get('analysis_ids') or [])} postings selected for analysis "
        f"were not analysed because the run's time limit ({limit:.0f} s of active time, "
        "pauses excluded) was reached. Skills, work mode and pay read from posting text "
        "cover only the postings that were analysed."
    ]


def canonicalize_skills(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    timing_warnings = time_limit_summary(state, runtime)
    extractions = [
        e
        for i, e in (state.get("extractions") or {}).items()
        if i in set(state.get("analysis_ids") or [])
    ]
    unknown = unknown_skill_strings(extractions)
    if not unknown:
        return {"skill_map": {}, "warnings": timing_warnings}
    if runtime.context.over_time_limit():
        # No LLM merge past the limit: the alias table still merges the variants it knows, and
        # the rest are counted as written (spacing variants grouped), as when the LLM fails.
        return {
            "skill_map": {},
            "warnings": [
                *timing_warnings,
                f"Skill-name merging LLM skipped for {len(unknown)} names because the run's "
                "time limit was reached; counted them as written (known aliases still merged).",
            ],
        }
    mapping: dict[str, str] = {}
    models, warnings = [], list(timing_warnings)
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
        fetch_log=state.get("fetch_log") or [],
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
