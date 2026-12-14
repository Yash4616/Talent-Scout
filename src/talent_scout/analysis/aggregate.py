"""Compute MarketStats from relevant postings and their verified extractions. Pure function."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime

from talent_scout.analysis import salary as salary_mod
from talent_scout.analysis.dedupe import core_title, normalize_company, normalize_title
from talent_scout.analysis.skills import count_skills
from talent_scout.config import Thresholds as T
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import WorkMode
from talent_scout.schemas.posting import FetchAttempt, Posting
from talent_scout.schemas.stats import (
    DemandStats,
    EmployerCount,
    FxNote,
    MarketStats,
    TitleStat,
    WorkModeStats,
)

# The "share posted in the last 7 days" is measured over postings from a fixed 30-day span,
# whatever window was searched: a broadened 60- or 90-day search would otherwise lower it just
# by adding older postings to the base.
FRESHNESS_BASIS_DAYS = 30

MIXED_SCOPE_NOTE = (
    "no market-wide estimate: the search was broadened, so the postings come from searches of "
    "different scope and no single Adzuna total matches them"
)


def _scope(a: FetchAttempt) -> tuple:
    """Everything that decides which postings a search can return, except the phrase."""
    return (a.country_code, a.where, a.distance_km, a.title_only, a.max_days_old)


def market_basis(
    fetch_log: Sequence[FetchAttempt],
) -> tuple[int | None, int | None, str | None]:
    """The Adzuna total an estimate may scale, the date window that total covers, and the
    reason there is none.

    The estimate scales a total by the relevance rate of ALL fetched postings, so the total
    must come from the same scope (location, radius, title-only, window) as every search that
    supplied postings. After a broadening the sample mixes scopes (the narrow first search and
    the wider later ones) and the log cannot say which posting came from which search, so no
    total is a clean basis: the estimate is omitted rather than biased. Searches that returned
    nothing add no postings and so do not mix the sample. Title variants share a scope; their
    totals overlap, so the largest is taken, not the sum.
    """
    sampled = {_scope(a) for a in fetch_log if a.returned}
    if len(sampled) > 1:
        return None, None, MIXED_SCOPE_NOTE
    usable = [a for a in fetch_log if a.total_available and not a.error and _scope(a) in sampled]
    if not usable:
        return None, None, None
    best = max(usable, key=lambda a: a.total_available or 0)
    return best.total_available, best.max_days_old, None


def _grouped_display(names: list[str], key_fn) -> list[tuple[str, int]]:
    """Group names by a normalised key; display the most common original spelling."""
    groups: dict[str, Counter] = defaultdict(Counter)
    for n in names:
        k = key_fn(n)
        if k:
            groups[k][n] += 1
    ranked = sorted(groups.values(), key=lambda c: (-sum(c.values()), c.most_common(1)[0][0]))
    return [(c.most_common(1)[0][0], sum(c.values())) for c in ranked]


def demand_stats(
    relevant: list[Posting],
    analysed: int,
    raw_count: int,
    reported_total: int | None,
    window_days: int,
    now: datetime,
    fetch_log: Sequence[FetchAttempt] | None = None,
) -> DemandStats:
    """`fetch_log`, when given, decides which Adzuna total the estimate rests on (see
    market_basis) and replaces `reported_total`. Without it, `reported_total` is trusted to
    come from searches covering `window_days`."""
    dated = [(p.id, (now - p.created).total_seconds() / 86400) for p in relevant if p.created]
    ages = [a for _, a in dated]
    buckets = Counter(
        "7" if a <= 7 else "14" if a <= 14 else "30" if a <= 30 else "older" for a in ages
    )
    in_window = sum(1 for a in ages if a <= window_days)
    # Freshness basis: a window no longer than the basis already is the basis, so every dated
    # posting counts (a 30-day search gives the same figures as before); a wider window counts
    # only the postings from the last FRESHNESS_BASIS_DAYS, in numerator and denominator alike.
    basis_days = min(window_days, FRESHNESS_BASIS_DAYS) if window_days else FRESHNESS_BASIS_DAYS
    if window_days and window_days <= FRESHNESS_BASIS_DAYS:
        fresh_ages = ages
    else:
        fresh_ages = [a for a in ages if a <= FRESHNESS_BASIS_DAYS]
    employers = _grouped_display([p.company for p in relevant if p.company], normalize_company)
    with_employer = sum(n for _, n in employers)
    top5 = sum(n for _, n in employers[:5])
    # a display name normalises to its own group's key, so these are the top-5 groups' postings
    top5_keys = {normalize_company(name) for name, _ in employers[:5]}
    top5_ids = sorted(
        p.id for p in relevant if p.company and normalize_company(p.company) in top5_keys
    )
    # The sample is capped by the plan's target, so it cannot show market size. Adzuna's own
    # total for the search, scaled by the relevance rate seen in the sample, can.
    basis_total, basis_window, note = reported_total, window_days, None
    if fetch_log is not None:
        basis_total, basis_window, note = market_basis(fetch_log)
    estimate = est_week = None
    if basis_total and raw_count and basis_total > raw_count:
        estimate = max(len(relevant), round(basis_total * len(relevant) / raw_count))
        # per week over the window the total itself covers, not the window of other searches
        est_week = estimate / (basis_window / 7) if basis_window else None
        if est_week is None:
            estimate = None
    # With mixed scopes no total describes the sample, so none is kept: the brief's grounding
    # check allows every DemandStats figure, and an omitted basis must not be citable.
    shown_total = None if note else basis_total if basis_total is not None else reported_total
    return DemandStats(
        raw_postings_fetched=raw_count,
        relevant_postings=len(relevant),
        analysed_postings=analysed,
        adzuna_reported_total=shown_total,
        window_days=window_days,
        posted_last_7d=buckets["7"],
        posted_8_to_14d=buckets["14"],
        posted_15_to_30d=buckets["30"],
        posted_older=buckets["older"],
        undated=len(relevant) - len(ages),
        freshness_basis_days=basis_days,
        dated_in_basis=len(fresh_ages),
        recent_posting_ids=sorted(pid for pid, a in dated if a <= 7),
        median_age_days=round(statistics.median(fresh_ages), 1) if fresh_ages else None,
        unique_employers=len(employers),
        postings_with_employer=with_employer,
        top_employers=[EmployerCount(name=n, postings=c) for n, c in employers[: T.TOP_EMPLOYERS]],
        top5_postings=top5,
        top5_posting_ids=top5_ids,
        top5_employer_share=(top5 / with_employer) if with_employer else None,
        postings_per_week=(in_window / (window_days / 7)) if window_days else None,
        estimated_relevant_total=estimate,
        estimated_per_week=est_week,
        estimate_window_days=basis_window if estimate is not None else None,
        market_estimate_note=note,
    )


def compute_market_stats(
    relevant: list[Posting],
    analysed_ids: list[str],
    extractions: dict[str, PostingExtraction],
    skill_map: dict[str, str],
    local_currency: str,
    report_currency: str,
    fx: FxNote | None,
    window_days: int,
    raw_count: int,
    reported_total: int | None,
    now: datetime,
    role: str = "",
    fetch_log: Sequence[FetchAttempt] | None = None,
) -> MarketStats:
    by_id = {p.id: p for p in relevant}
    analysed = [by_id[i] for i in analysed_ids if i in by_id]
    extracted = [extractions[p.id] for p in analysed if p.id in extractions]

    # Salary: structured fields work without an extraction, so every relevant posting's are used
    # even when only a sample was read in depth; pay stated only in the text needs a reading.
    outcomes = [salary_mod.observe(p, extractions.get(p.id), local_currency) for p in relevant]
    rate = fx.rate if fx else 1.0
    salary = salary_mod.summarise(outcomes, len(relevant), report_currency, fx_rate=rate)
    if fx:
        salary = salary.model_copy(update={"fx": fx})

    work = WorkModeStats()
    for ex in extracted:
        setattr(work, ex.work_mode.value, getattr(work, ex.work_mode.value) + 1)
        if ex.work_mode in (WorkMode.REMOTE, WorkMode.HYBRID):
            work.flexible_posting_ids.append(ex.posting_id)
    # postings that failed extraction are 'unknown', not silently dropped
    work.unknown += len(analysed) - len(extracted)

    titles = _grouped_display([p.title for p in relevant], normalize_title)
    cores = _grouped_display([core_title(p.title) for p in relevant], normalize_title)
    return MarketStats(
        demand=demand_stats(
            relevant, len(analysed), raw_count, reported_total, window_days, now, fetch_log
        ),
        salary=salary,
        skills=count_skills(
            extracted,
            len(extracted),
            skill_map,
            top_n=T.TOP_SKILLS,
            role=role,
            min_postings=T.SKILL_MIN_POSTINGS,
        ),
        work_mode=work,
        top_titles=[TitleStat(title=t, postings=n) for t, n in titles[:5]],
        core_titles=[TitleStat(title=t, postings=n) for t, n in cores[:5]],
        extraction_coverage=len(extracted),
    )
