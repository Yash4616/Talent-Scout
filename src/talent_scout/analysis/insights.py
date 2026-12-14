"""Turn MarketStats into evidence-backed insights with rule-based confidence tags.

Each insight carries display-ready `facts`: the only numbers the brief writer may cite.
For every insight, `n_postings` is the base a share is measured over and `supporting_total` /
`supporting_posting_ids` are the postings that show the finding itself (for "SQL in 9 of 242":
242 and the 9 postings naming SQL).
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from talent_scout.analysis.confidence import (
    proportion_confidence,
    salary_confidence,
)
from talent_scout.config import Thresholds as T
from talent_scout.schemas.common import Confidence
from talent_scout.schemas.stats import Insight, MarketStats

MAX_IDS = 10


def round_money(value: float) -> float:
    """Nearest thousand (whole units below 10,000), halves rounded up. Used for both the text
    and the salary band, so the two can never disagree (1,162,500 -> 1,163,000 in both)."""
    step = Decimal(1000) if value >= 10_000 else Decimal(1)
    return float((Decimal(str(value)) / step).quantize(Decimal(1), ROUND_HALF_UP) * step)


def fmt_money(value: float, currency: str) -> str:
    return f"{currency} {round_money(value):,.0f}"


def fmt_pct(share: float) -> str:
    return f"{share:.0%}"


def work_mode_confidence(flexible: int, stated: int, n: int) -> tuple[Confidence, str]:
    """The share is over every analysed posting, but it can only be as sure as the number of
    postings that say anything about work mode: a posting that is silent is not on-site."""
    conf, why = proportion_confidence(flexible, n)
    coverage = f"work mode stated in {stated} of {n} postings"
    if stated < T.WORK_MODE_MIN_STATED:
        return Confidence.LOW, f"{why}; only {coverage}, so the share is a lower bound"
    if conf is Confidence.HIGH and stated / n < T.WORK_MODE_HIGH_MIN_STATED_SHARE:
        return Confidence.MEDIUM, f"{why}; {coverage}, so the share is a lower bound"
    return conf, f"{why}; {coverage}"


def build_insights(
    stats: MarketStats,
    role: str,
    location: str,
    demand_conf: tuple[Confidence, str],
    relevant_ids: list[str],
) -> list[Insight]:
    d, s = stats.demand, stats.salary
    out: list[Insight] = []
    ids_sample = sorted(relevant_ids)[:MAX_IDS]

    # 1. Demand volume
    per_week = f"{d.postings_per_week:.0f}" if d.postings_per_week is not None else "n/a"
    # Relevant postings are found and counted; fewer may be read in depth (a sample in large
    # markets), so this count is never called "analysed" (the brief prompt says so too).
    facts = {
        "relevant_postings": str(d.relevant_postings),
        "relevant_postings_means": "relevant postings found and counted, not read in depth",
        "unique_employers": str(d.unique_employers),
        "window_days": str(d.window_days),
        "postings_per_week": per_week,
    }
    text = (
        f"{d.relevant_postings} relevant {role} postings in {location} from "
        f"{d.unique_employers} employers in the last {d.window_days} days "
        f"(about {per_week} per week)."
    )
    # The estimate is printed only when it rests on one search scope (aggregate.market_basis);
    # otherwise the text gives the sample alone and the confidence detail says why.
    if (
        d.estimated_relevant_total is not None
        and d.estimated_per_week is not None
        and d.adzuna_reported_total
    ):
        facts["adzuna_reported_total"] = f"{d.adzuna_reported_total:,}"
        facts["estimated_relevant_total"] = f"{d.estimated_relevant_total:,}"
        facts["estimated_per_week"] = f"{d.estimated_per_week:.0f}"
        est_days = d.estimate_window_days or d.window_days
        over = ""
        if est_days != d.window_days:  # say which window the weekly figure is over
            facts["estimate_window_days"] = str(est_days)
            over = f" over the {est_days} days that search covered"
        text = (
            f"{d.relevant_postings} relevant {role} postings were found in {location} from "
            f"{d.unique_employers} employers over the last {d.window_days} days. Adzuna reports "
            f"{d.adzuna_reported_total:,} matching postings for this search; scaled by the "
            f"relevance rate seen here, that is roughly {d.estimated_relevant_total:,} relevant "
            f"postings (about {d.estimated_per_week:.0f} per week{over}), an estimate rather "
            f"than a count."
        )
    demand_why = demand_conf[1]
    if d.market_estimate_note:
        demand_why = f"{demand_why}; {d.market_estimate_note}"
    out.append(
        Insight(
            id="demand_volume",
            dimension="demand",
            facts=facts,
            default_text=text,
            n_postings=d.relevant_postings,
            confidence=demand_conf[0],
            confidence_reason=demand_why,
            supporting_posting_ids=ids_sample,
            supporting_total=d.relevant_postings,
        )
    )

    # 2. Recency, over a fixed basis (the last 30 days, or the window if shorter) so a widened
    # search window does not lower the share by adding older postings to the base. Not given
    # for a basis of 7 days or less: every posting in it is from the last 7 days.
    base = d.freshness_base
    if d.freshness_measurable:
        basis = d.freshness_days
        conf, why = proportion_confidence(d.posted_last_7d, base)
        share = d.posted_last_7d / base
        median = f"{d.median_age_days:.0f}" if d.median_age_days is not None else None
        lead = (
            f"Of the {base} postings from the last {basis} days, {fmt_pct(share)} "
            f"({d.posted_last_7d}) were posted in the last 7 days"
        )
        out.append(
            Insight(
                id="demand_recency",
                dimension="demand",
                facts={
                    "posted_last_7d": str(d.posted_last_7d),
                    "share_last_7d": fmt_pct(share),
                    "dated_postings": str(base),
                    "basis_days": str(basis),
                    "median_age_days": median or "n/a",
                },
                default_text=(
                    f"{lead}; the median one is {median} days old."
                    if median is not None
                    else f"{lead}."
                ),
                n_postings=base,
                confidence=conf,
                confidence_reason=f"{why}; basis: postings from the last {basis} days",
                supporting_posting_ids=d.recent_posting_ids[:MAX_IDS],
                supporting_total=d.posted_last_7d,
            )
        )

    # 3. Top employers
    if d.top_employers:
        known = d.postings_with_employer
        conf, why = proportion_confidence(d.top5_postings, known)
        names = ", ".join(f"{e.name} ({e.postings})" for e in d.top_employers[:3])
        out.append(
            Insight(
                id="top_employers",
                dimension="demand",
                facts={
                    "top_employers": names,
                    "top5_share": fmt_pct(d.top5_employer_share or 0),
                    "unique_employers": str(d.unique_employers),
                },
                default_text=(
                    f"Top hiring employers: {names}. The top 5 employers account for "
                    f"{fmt_pct(d.top5_employer_share or 0)} of postings that name an employer."
                ),
                n_postings=known,
                confidence=conf,
                confidence_reason=why,
                supporting_posting_ids=d.top5_posting_ids[:MAX_IDS],
                supporting_total=d.top5_postings,
            )
        )

    # 4. Salary level
    if s.median is not None:
        conf, why = salary_confidence(s)
        obs_ids = [o.posting_id for o in s.observations]
        out.append(
            Insight(
                id="salary_range",
                dimension="compensation",
                facts={
                    "median": fmt_money(s.median, s.currency),
                    "p25": fmt_money(s.p25, s.currency),
                    "p75": fmt_money(s.p75, s.currency),
                    "disclosed_postings": str(s.disclosed_postings),
                    "period": "per year",
                },
                default_text=(
                    f"Disclosed pay has a median of {fmt_money(s.median, s.currency)} per year, with "
                    f"the middle 50% between {fmt_money(s.p25, s.currency)} and "
                    f"{fmt_money(s.p75, s.currency)} ({s.disclosed_postings} postings)."
                ),
                n_postings=s.disclosed_postings,
                confidence=conf,
                confidence_reason=why,
                supporting_posting_ids=sorted(obs_ids)[:MAX_IDS],
                supporting_total=len(obs_ids),
            )
        )

    # 5. Pay transparency (a High-confidence "almost nobody discloses pay" is a real finding)
    if s.analysed_postings:
        stated = s.pay_stated_postings or s.disclosed_postings
        conf, why = proportion_confidence(stated, s.analysed_postings)
        out.append(
            Insight(
                id="pay_disclosure",
                dimension="compensation",
                # the job-board-estimate count is only a finding when some were excluded
                facts={
                    "disclosure_share": fmt_pct(s.disclosure_share or 0),
                    "disclosed_postings": str(stated),
                    "analysed_postings": str(s.analysed_postings),
                    **(
                        {"predicted_excluded": str(s.predicted_excluded)}
                        if s.predicted_excluded
                        else {}
                    ),
                },
                default_text=(
                    f"{fmt_pct(s.disclosure_share or 0)} of postings ({stated} of "
                    f"{s.analysed_postings}) disclose pay"
                    + (
                        f"; {s.predicted_excluded} job-board salary estimates were excluded."
                        if s.predicted_excluded
                        else "."
                    )
                ),
                n_postings=s.analysed_postings,
                confidence=conf,
                confidence_reason=why,
                # ids: postings whose pay was usable (a subset of those stating pay)
                supporting_posting_ids=sorted(o.posting_id for o in s.observations)[:MAX_IDS],
                supporting_total=stated,
            )
        )

    # 6. Skills (top 5, each its own insight so each gets its own confidence)
    n = stats.extraction_coverage
    for rank, sk in enumerate(stats.skills[:5], start=1):
        conf, why = proportion_confidence(
            sk.postings, n, min_k_high=T.SKILL_HIGH_MIN_K, min_k_medium=T.SKILL_MED_MIN_K
        )
        out.append(
            Insight(
                id=f"skill_{rank}",
                dimension="skills",
                facts={
                    "skill": sk.skill,
                    "share": fmt_pct(sk.share),
                    "postings": str(sk.postings),
                    "analysed": str(n),
                },
                default_text=(
                    f"{sk.skill} is requested in {fmt_pct(sk.share)} of postings "
                    f"({sk.postings} of {n})."
                ),
                n_postings=n,
                confidence=conf,
                confidence_reason=why,
                supporting_posting_ids=sk.posting_ids[:MAX_IDS],
                supporting_total=sk.postings,
            )
        )

    # 7. Work mode (only what postings explicitly state)
    w = stats.work_mode
    if n and w.known:
        flexible = w.remote + w.hybrid
        unstated = max(n - w.known, 0)
        conf, why = work_mode_confidence(flexible, w.known, n)
        out.append(
            Insight(
                id="work_mode",
                dimension="work_mode",
                facts={
                    "remote": str(w.remote),
                    "hybrid": str(w.hybrid),
                    "onsite": str(w.onsite),
                    "flexible_share": fmt_pct(flexible / n),
                    "analysed": str(n),
                    "stated": str(w.known),
                    "unstated": str(unstated),
                },
                default_text=(
                    f"{fmt_pct(flexible / n)} of postings explicitly offer remote or hybrid work "
                    f"({w.remote} remote, {w.hybrid} hybrid, {w.onsite} on-site; {unstated} of "
                    f"{n} do not state a work mode)."
                ),
                n_postings=n,
                confidence=conf,
                confidence_reason=why,
                supporting_posting_ids=sorted(w.flexible_posting_ids)[:MAX_IDS],
                supporting_total=flexible,
            )
        )
    return out
