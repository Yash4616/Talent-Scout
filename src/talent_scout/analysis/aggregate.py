"""Compute MarketStats from relevant postings and their verified extractions. Pure function."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from datetime import datetime

from talent_scout.analysis import salary as salary_mod
from talent_scout.analysis.dedupe import core_title, normalize_company, normalize_title
from talent_scout.analysis.skills import count_skills
from talent_scout.config import Thresholds as T
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import WorkMode
from talent_scout.schemas.posting import Posting
from talent_scout.schemas.stats import (
    DemandStats,
    EmployerCount,
    FxNote,
    MarketStats,
    TitleStat,
    WorkModeStats,
)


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
) -> DemandStats:
    ages = [(now - p.created).total_seconds() / 86400 for p in relevant if p.created]
    buckets = Counter(
        "7" if a <= 7 else "14" if a <= 14 else "30" if a <= 30 else "older" for a in ages
    )
    in_window = sum(1 for a in ages if a <= window_days)
    employers = _grouped_display([p.company for p in relevant if p.company], normalize_company)
    with_employer = sum(n for _, n in employers)
    top5 = sum(n for _, n in employers[:5])
    # The sample is capped by the plan's target, so it cannot show market size. Adzuna's own
    # total for the search, scaled by the relevance rate seen in the sample, can.
    estimate = est_week = None
    if reported_total and raw_count and reported_total > raw_count:
        estimate = max(len(relevant), round(reported_total * len(relevant) / raw_count))
        est_week = estimate / (window_days / 7) if window_days else None
    return DemandStats(
        raw_postings_fetched=raw_count,
        relevant_postings=len(relevant),
        analysed_postings=analysed,
        adzuna_reported_total=reported_total,
        window_days=window_days,
        posted_last_7d=buckets["7"],
        posted_8_to_14d=buckets["14"],
        posted_15_to_30d=buckets["30"],
        posted_older=buckets["older"],
        undated=len(relevant) - len(ages),
        median_age_days=round(statistics.median(ages), 1) if ages else None,
        unique_employers=len(employers),
        postings_with_employer=with_employer,
        top_employers=[EmployerCount(name=n, postings=c) for n, c in employers[: T.TOP_EMPLOYERS]],
        top5_postings=top5,
        top5_employer_share=(top5 / with_employer) if with_employer else None,
        postings_per_week=(in_window / (window_days / 7)) if window_days else None,
        estimated_relevant_total=estimate,
        estimated_per_week=est_week,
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
) -> MarketStats:
    by_id = {p.id: p for p in relevant}
    analysed = [by_id[i] for i in analysed_ids if i in by_id]
    extracted = [extractions[p.id] for p in analysed if p.id in extractions]

    # Salary: structured fields work without an extraction; text salaries need one.
    outcomes = [salary_mod.observe(p, extractions.get(p.id), local_currency) for p in analysed]
    rate = fx.rate if fx else 1.0
    salary = salary_mod.summarise(outcomes, len(analysed), report_currency, fx_rate=rate)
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
        demand=demand_stats(relevant, len(analysed), raw_count, reported_total, window_days, now),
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
