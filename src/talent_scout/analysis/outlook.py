"""Hiring outlook: a transparent points rubric over demand-side signals.

Honest limitation: job postings measure employer DEMAND only. There is no talent-supply data
(candidate counts, applications per posting), so this is a demand-pressure proxy, and the
thresholds are PROVISIONAL until calibrated. The LLM phrases the reason but cannot change the label.
"""

from __future__ import annotations

from talent_scout.config import Thresholds as T
from talent_scout.schemas.common import Confidence, Outlook, Seniority
from talent_scout.schemas.stats import MarketStats, OutlookAssessment


def assess_outlook(
    stats: MarketStats,
    seniority: Seniority | None,
    broaden_rounds: int,
    demand_conf: Confidence,
) -> OutlookAssessment:
    d = stats.demand
    points = 0
    signals: list[str] = []

    # Prefer the market-wide estimate: the sample rate is capped by the fetch target.
    if d.estimated_per_week is not None:
        weekly, basis = d.estimated_per_week, "estimated market-wide"
    else:
        weekly, basis = d.postings_per_week or 0.0, "all found"
    if weekly >= T.OUTLOOK_HIGH_WEEKLY:
        points += 2
        signals.append(f"high posting volume (~{weekly:.0f} relevant postings/week, {basis}): +2")
    elif weekly >= T.OUTLOOK_MED_WEEKLY:
        points += 1
        signals.append(f"moderate posting volume (~{weekly:.0f}/week, {basis}): +1")
    else:
        signals.append(f"low posting volume (~{weekly:.1f}/week, {basis}): +0")

    top5 = d.top5_employer_share
    if (
        d.unique_employers >= T.OUTLOOK_BROAD_EMPLOYERS
        and top5 is not None
        and top5 <= T.OUTLOOK_MAX_TOP5_SHARE
    ):
        points += 1
        signals.append(
            f"many employers competing ({d.unique_employers} employers in the sample, top 5 "
            f"hold {top5:.0%}): +1"
        )

    # over the fixed freshness basis, so a broadened (wider) window does not lower the share;
    # no signal over a basis of 7 days or less, where the share is 100% by construction
    base = d.freshness_base
    if d.freshness_measurable:
        fresh = d.posted_last_7d / base
        if fresh >= T.OUTLOOK_FRESH_SHARE:
            points += 1
            signals.append(
                f"{fresh:.0%} of postings from the last {d.freshness_days} days were "
                "posted in the last 7 days: +1"
            )

    if seniority in (Seniority.SENIOR, Seniority.LEAD, Seniority.EXECUTIVE):
        points += 1
        signals.append(f"{seniority.value}-level role (smaller talent pool): +1")

    if broaden_rounds > 0:
        # Neutral on purpose: few postings can mean little demand, or a niche role with a small
        # talent pool. Postings cannot tell the two apart, so it moves the label neither way.
        signals.append(
            f"search had to be broadened {broaden_rounds}x to find postings (small local "
            "sample; could be low demand or a niche role): +0"
        )

    if points >= T.OUTLOOK_HARD_MIN_POINTS:
        label = Outlook.HARD_TO_FILL
    elif points >= T.OUTLOOK_COMPETITIVE_MIN_POINTS:
        label = Outlook.COMPETITIVE
    else:
        label = Outlook.FAVOURABLE
    # The label can't be more certain than the demand evidence it rests on, and below the
    # "enough postings" floor it is not a finding at all: the brief says so instead of
    # presenting a low-data rubric score (0 postings would otherwise read as "Favourable").
    sufficient = d.relevant_postings >= T.MIN_RELEVANT_POSTINGS
    if not sufficient:
        demand_conf = Confidence.LOW
        signals.append(
            f"only {d.relevant_postings} relevant postings (fewer than "
            f"{T.MIN_RELEVANT_POSTINGS}): not enough data to judge; the label is indicative only"
        )
    return OutlookAssessment(
        label=label,
        points=points,
        signals=signals,
        confidence=demand_conf,
        sufficient_data=sufficient,
    )
