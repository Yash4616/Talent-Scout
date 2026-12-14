"""Audit 2026-12-13, M3 and L7.

M3: the 7-day freshness share is measured over a fixed 30-day basis, so a broadened 60-day
window does not dilute it; the market-size estimate rests only on an Adzuna total from the one
search scope every fetched posting came from, and is omitted when the scopes are mixed.
L7: the insights table shows each finding's own supporting count ("9" for "9 of 242").
"""

from __future__ import annotations

import statistics
from datetime import timedelta
from types import SimpleNamespace

import pytest

from talent_scout.analysis.aggregate import MIXED_SCOPE_NOTE, demand_stats
from talent_scout.analysis.grounding import allowed_from, ungrounded_numbers
from talent_scout.analysis.insights import build_insights, fmt_pct
from talent_scout.analysis.outlook import assess_outlook
from talent_scout.graph.nodes.brief import _allowed_numbers
from talent_scout.render.markdown import render_markdown
from talent_scout.schemas.brief import (
    BriefInsight,
    HiringOutlook,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from talent_scout.schemas.common import Confidence, Outlook
from talent_scout.schemas.posting import FetchAttempt, Posting
from talent_scout.schemas.stats import (
    DemandStats,
    Insight,
    MarketStats,
    SalaryStats,
    SkillStat,
    WorkModeStats,
)
from tests.fakes import NOW, make_postings

HIGH = (Confidence.HIGH, "test basis")


def aged(ages: list[float], prefix: str = "a") -> list[Posting]:
    return [
        Posting(
            id=f"{prefix}{i}",
            title="Data Analyst",
            company=f"Company {i % 6}",
            created=NOW - timedelta(days=age),
        )
        for i, age in enumerate(ages)
    ]


def no_salary(analysed: int = 0) -> SalaryStats:
    return SalaryStats(
        currency="USD",
        analysed_postings=analysed,
        disclosed_postings=0,
        disclosure_share=None,
        predicted_excluded=0,
        unparseable=0,
        outliers_removed=0,
        converted_from_other_period=0,
    )


def market(
    demand: DemandStats,
    skills: list[SkillStat] | None = None,
    coverage: int = 0,
    salary: SalaryStats | None = None,
    work: WorkModeStats | None = None,
) -> MarketStats:
    return MarketStats(
        demand=demand,
        salary=salary or no_salary(),
        skills=skills or [],
        work_mode=work or WorkModeStats(),
        top_titles=[],
        extraction_coverage=coverage,
    )


def insights_of(stats: MarketStats, relevant_ids: list[str] | None = None) -> dict[str, Insight]:
    found = build_insights(stats, "Data Analyst", "Bangalore", HIGH, relevant_ids or [])
    return {i.id: i for i in found}


def grounded(ins: Insight) -> bool:
    """The insight's own sentence uses only its own facts (what validate_brief checks)."""
    return (
        ungrounded_numbers(ins.default_text, allowed_from([], [], list(ins.facts.values()))) == []
    )


def attempt(
    what: str,
    *,
    where: str | None = "Austin",
    days: int = 30,
    returned: int = 50,
    total: int | None = 100,
    round_: int = 0,
    title_only: bool = True,
    error: str | None = None,
) -> FetchAttempt:
    return FetchAttempt(
        round=round_,
        source="plan",
        what=what,
        where=where,
        country_code="us",
        max_days_old=days,
        distance_km=None,
        title_only=title_only,
        returned=returned,
        total_available=total,
        error=error,
    )


# ---- M3: freshness on a fixed 30-day basis ----------------------------------------------------
def test_freshness_share_uses_a_30_day_basis_when_the_window_is_60_days():
    # 10 postings 3 days old, 10 at 20 days, 20 at 45 days (only a 60-day search finds those)
    relevant = aged([3] * 10 + [20] * 10 + [45] * 20)
    d = demand_stats(relevant, 40, raw_count=40, reported_total=None, window_days=60, now=NOW)
    assert d.posted_last_7d == 10
    assert d.freshness_basis_days == 30
    assert d.dated_in_basis == d.freshness_base == 20  # not 40: the 45-day-old ones are out
    assert d.median_age_days == 11.5  # median of the 30-day basis, not of all 40
    assert d.recent_posting_ids == sorted(f"a{i}" for i in range(10))

    rec = insights_of(market(d))["demand_recency"]
    assert rec.facts["share_last_7d"] == "50%"  # the 60-day base would have said 25%
    assert rec.facts["basis_days"] == "30"
    assert "Of the 20 postings from the last 30 days, 50% (10) were posted in the last 7 days" in (
        rec.default_text
    )
    assert "basis: postings from the last 30 days" in rec.confidence_reason
    assert rec.n_postings == 20 and rec.supporting_total == 10
    assert rec.supporting_posting_ids == d.recent_posting_ids
    assert grounded(rec)

    signals = assess_outlook(market(d), None, 1, Confidence.MEDIUM).signals
    assert any(
        s.startswith("50% of postings from the last 30 days were posted in the last 7 days")
        for s in signals
    )


def test_freshness_figures_are_unchanged_when_the_window_is_30_days():
    # one posting 30.5 days old: the job board's 30-day window runs on its own clock, and a
    # 30-day search keeps counting it exactly as before
    relevant = make_postings(40) + aged([30.5], prefix="edge")
    d = demand_stats(relevant, 41, raw_count=41, reported_total=None, window_days=30, now=NOW)
    old_base = d.relevant_postings - d.undated
    assert d.freshness_basis_days == 30
    assert d.dated_in_basis == old_base == 41
    ages = [(NOW - p.created).total_seconds() / 86400 for p in relevant]
    assert d.median_age_days == round(statistics.median(ages), 1)
    assert d.posted_last_7d == 16  # ages i % 25 <= 7 for i in 0..39

    rec = insights_of(market(d))["demand_recency"]
    assert rec.facts["share_last_7d"] == fmt_pct(16 / 41) == "39%"
    assert rec.facts["dated_postings"] == "41"
    assert rec.default_text.startswith("Of the 41 postings from the last 30 days, 39% (16)")
    assert grounded(rec)


def test_no_recency_finding_or_outlook_point_over_a_7_day_basis():
    # a 7-day search: every posting is from the last 7 days, so "100% were posted in the last
    # 7 days" is true by construction and says nothing about the market
    relevant = aged([1, 2, 3, 4, 5, 6] * 5)
    d = demand_stats(relevant, 30, raw_count=30, reported_total=None, window_days=7, now=NOW)
    assert d.freshness_basis_days == 7 and d.posted_last_7d == d.freshness_base == 30
    assert not d.freshness_measurable
    assert "demand_recency" not in insights_of(market(d))
    signals = assess_outlook(market(d), None, 0, Confidence.HIGH).signals
    assert not any("posted in the last 7 days" in s for s in signals)


def test_recency_text_names_the_days_its_base_actually_spans():
    # a 14-day window: the basis is the window, and the text says 14 days, not 30
    d = demand_stats(
        aged([3] * 10 + [10] * 10), 20, raw_count=20, reported_total=None, window_days=14, now=NOW
    )
    rec = insights_of(market(d))["demand_recency"]
    assert rec.default_text.startswith("Of the 20 postings from the last 14 days, 50% (10)")
    assert rec.facts["basis_days"] == "14"
    assert grounded(rec)

    # stats built without dated_in_basis (saved before the fixed basis) count every dated
    # posting of the 60-day window, so the text says 60 days, not the field's default of 30
    wide = demand_stats(
        aged([3] * 10 + [20] * 10 + [45] * 20),
        40,
        raw_count=40,
        reported_total=None,
        window_days=60,
        now=NOW,
    )
    legacy = wide.model_copy(update={"dated_in_basis": None, "freshness_basis_days": 30})
    assert legacy.freshness_base == 40 and legacy.freshness_days == 60
    rec = insights_of(market(legacy))["demand_recency"]
    assert rec.default_text.startswith("Of the 40 postings from the last 60 days, 25% (10)")


# ---- M3: market-size estimate from one scope only ---------------------------------------------
def test_estimate_uses_the_one_scope_all_postings_came_from():
    log = [
        attempt("software engineer", returned=200, total=453),
        attempt("software developer", returned=79, total=79),
        attempt("programmer", returned=5, total=5),
        # a broadened search that failed and returned nothing adds no postings to the sample
        attempt("developer", where="Texas", days=60, returned=0, total=None, round_=1, error="x"),
    ]
    relevant = make_postings(120)
    d = demand_stats(
        relevant, 120, raw_count=150, reported_total=None, window_days=30, now=NOW, fetch_log=log
    )
    assert d.adzuna_reported_total == 453  # the largest variant total, not the sum
    assert d.estimated_relevant_total == 362  # round(453 * 120 / 150)
    assert d.estimate_window_days == 30
    assert d.estimated_per_week == pytest.approx(362 / (30 / 7))
    assert d.market_estimate_note is None

    vol = insights_of(market(d))["demand_volume"]
    assert "453" in vol.default_text and "roughly 362 relevant postings" in vol.default_text
    assert "an estimate rather than a count" in vol.default_text
    assert "estimate_window_days" not in vol.facts  # same window as the sample: nothing to add
    assert grounded(vol)


def test_estimate_per_week_uses_the_window_its_total_came_from():
    # broadening widened the plan to 60 days, but that round returned nothing: every posting
    # and the only total come from the 30-day search, so the weekly figure is over 30 days
    log = [
        attempt("data analyst", returned=40, total=300),
        attempt("data analyst", days=60, title_only=False, returned=0, total=0, round_=1),
    ]
    relevant = make_postings(30)
    d = demand_stats(
        relevant, 30, raw_count=40, reported_total=None, window_days=60, now=NOW, fetch_log=log
    )
    assert d.estimated_relevant_total == 225  # round(300 * 30 / 40)
    assert d.estimate_window_days == 30
    assert d.estimated_per_week == pytest.approx(52.5)  # 225 / (30 / 7), not 225 / (60 / 7)

    vol = insights_of(market(d))["demand_volume"]
    assert vol.facts["estimate_window_days"] == "30"
    assert "over the 30 days that search covered" in vol.default_text
    assert grounded(vol)


def test_estimate_is_omitted_when_the_sample_mixes_search_scopes():
    log = [
        attempt("data analyst", where="Bangalore", returned=8, total=8),
        attempt(
            "data analyst",
            where="Bangalore",
            days=60,
            title_only=False,
            returned=25,
            total=900,
            round_=1,
        ),
        attempt(
            "data analyst",
            where="Karnataka",
            days=90,
            title_only=False,
            returned=60,
            total=2000,
            round_=2,
        ),
    ]
    relevant = make_postings(40)
    # the old path would have scaled 2000 by 40/93; the fetch log shows no clean basis for it
    d = demand_stats(
        relevant, 40, raw_count=93, reported_total=2000, window_days=90, now=NOW, fetch_log=log
    )
    assert d.estimated_relevant_total is None
    assert d.estimated_per_week is None
    assert d.estimate_window_days is None
    assert d.market_estimate_note == MIXED_SCOPE_NOTE
    # no total is kept either (not even the 2000 passed in), so the brief can't cite one
    assert d.adzuna_reported_total is None

    vol = insights_of(market(d))["demand_volume"]
    assert "Adzuna" not in vol.default_text and "estimate" not in vol.default_text.lower()
    assert "2,000" not in vol.default_text and "estimated_relevant_total" not in vol.facts
    assert MIXED_SCOPE_NOTE in vol.confidence_reason
    assert grounded(vol)

    outlook = assess_outlook(market(d), None, 2, Confidence.LOW)
    signals = outlook.signals
    assert "all found" in signals[0]  # the outlook falls back to the sample's own rate

    # the brief writer's grounding check does not allow the omitted total
    state = {
        "stats": market(d),
        "outlook": outlook,
        "insights": list(insights_of(market(d)).values()),
        "plan": SimpleNamespace(distance_km=None),
        "warnings": [],
    }
    allowed = _allowed_numbers(state)  # type: ignore[arg-type]
    assert ungrounded_numbers("Adzuna reports 2,000 matching postings.", allowed)
    assert ungrounded_numbers("There are 40 relevant postings.", allowed) == []


# ---- L7: the table shows each finding's own count ---------------------------------------------
def _brief(insights: list[Insight]) -> MarketBrief:
    return MarketBrief(
        role="Software Engineer",
        location="Austin",
        summary="Test summary. Second sentence.",
        insights=[
            BriefInsight(
                id=i.id,
                dimension=i.dimension,
                text=i.default_text,
                confidence=i.confidence,
                confidence_reason=i.confidence_reason,
                n_postings=i.n_postings,
                supporting_posting_ids=i.supporting_posting_ids,
                supporting_total=i.supporting_total,
            )
            for i in insights
        ],
        recommendations=Recommendations(
            suggested_title="Software Engineer",
            title_basis="test",
            salary_band=None,
            salary_note="none",
            lead_skills=[],
        ),
        hiring_outlook=HiringOutlook(
            label=Outlook.COMPETITIVE, reason="test", signals=[], confidence=Confidence.HIGH
        ),
        run_notes=RunNotes(
            request_text="Engineer, Texas",
            questions_asked=[],
            plan_review="",
            assumptions=[],
            postings_fetched=40,
            postings_relevant=40,
            postings_analysed=40,
            broaden_rounds=0,
            enough_postings=True,
            fetch_attempts=[],
            warnings=[],
            models_used=[],
            prompt_version="test",
            brief_generation="template",
            data_source="test",
            generated_at=NOW,
        ),
    )


def test_skill_row_shows_the_skills_own_count_not_the_base():
    ids = [f"p{i}" for i in range(9)]
    java = SkillStat(
        skill="Java", postings=9, share=9 / 242, ci_low=0.02, ci_high=0.07, posting_ids=ids
    )
    relevant = make_postings(40)
    d = demand_stats(relevant, 40, raw_count=40, reported_total=None, window_days=30, now=NOW)
    found = build_insights(
        market(d, skills=[java], coverage=242),
        "Software Engineer",
        "Austin",
        HIGH,
        [p.id for p in relevant],
    )
    sk = next(i for i in found if i.id == "skill_1")
    assert "(9 of 242)" in sk.default_text
    assert sk.n_postings == 242  # the base
    assert sk.supporting_total == 9 and sk.supporting_posting_ids == ids  # postings naming Java

    md = render_markdown(_brief(found))
    assert "| # | Finding | Confidence | Supporting postings |" in md
    row = next(line for line in md.splitlines() if "Java is requested" in line)
    assert row.endswith("| 9 |")
    lines = md.splitlines()
    for n, ins in enumerate(found, start=1):  # every row: its own supporting count
        line = next(x for x in lines if x.startswith(f"| {n} | "))
        assert line.endswith(f"| {ins.supporting_total} |")


def test_every_insight_type_counts_its_own_supporting_postings():
    relevant = make_postings(40)
    by_id = {p.id: p for p in relevant}
    d = demand_stats(relevant, 40, raw_count=40, reported_total=None, window_days=30, now=NOW)
    salary = no_salary(analysed=40).model_copy(
        update={"disclosed_postings": 5, "pay_stated_postings": 6, "disclosure_share": 6 / 40}
    )
    flexible = ["p1", "p2", "p3", "p4", "p5"]
    work = WorkModeStats(remote=2, hybrid=3, onsite=4, flexible_posting_ids=flexible)
    got = insights_of(market(d, coverage=40, salary=salary, work=work), [p.id for p in relevant])

    assert got["demand_volume"].supporting_total == 40  # every relevant posting

    rec = got["demand_recency"]
    assert rec.supporting_total == d.posted_last_7d == 16
    assert all(
        (NOW - by_id[i].created).total_seconds() / 86400 <= 7 for i in rec.supporting_posting_ids
    )

    emp = got["top_employers"]
    top5 = {e.name for e in d.top_employers[:5]}
    assert emp.supporting_total == d.top5_postings == len(d.top5_posting_ids) == 19
    assert emp.n_postings == d.postings_with_employer == 40
    assert all(by_id[i].company in top5 for i in emp.supporting_posting_ids)

    pay = got["pay_disclosure"]
    assert "(6 of 40)" in pay.default_text
    assert pay.supporting_total == 6 and pay.n_postings == 40

    wm = got["work_mode"]
    assert wm.supporting_total == 5 and wm.supporting_posting_ids == flexible


# ---- requirements audit 2026-12-14 (second pass): relevant is not analysed ---------------------
@pytest.mark.parametrize("with_estimate", [True, False])
def test_demand_volume_counts_relevant_postings_and_never_calls_them_analysed(with_estimate):
    """238 relevant postings were found but only a sample was read in depth: the demand
    insight must say "relevant postings ... found", never "analysed"."""
    log = [attempt("software engineer", returned=200, total=453)] if with_estimate else []
    relevant = make_postings(120)
    d = demand_stats(
        relevant, 120, raw_count=150, reported_total=None, window_days=30, now=NOW, fetch_log=log
    )
    assert (d.estimated_relevant_total is not None) is with_estimate
    vol = insights_of(market(d))["demand_volume"]
    assert "120 relevant" in vol.default_text and " postings" in vol.default_text
    assert "analysed" not in vol.default_text and "read" not in vol.default_text.split()
    assert vol.facts["relevant_postings"] == "120"
    assert vol.facts["relevant_postings_means"].startswith("relevant postings found")
    assert grounded(vol)


def test_brief_prompt_keeps_relevant_and_read_in_depth_apart():
    from talent_scout.prompts import PROMPT_VERSION
    from talent_scout.prompts.analysis import BRIEF_SYSTEM

    prose = " ".join(BRIEF_SYSTEM.split())
    assert 'never describe it as "analysed" or "read"' in prose
    assert "read in depth is a different number" in prose
    assert PROMPT_VERSION == "2026-12-14.16"
