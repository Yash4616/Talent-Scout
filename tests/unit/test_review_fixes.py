"""Regression tests for the issues found in the code review (one test per finding)."""

from __future__ import annotations

import pytest

from talent_scout.analysis.grounding import allowed_from, sentence_count, ungrounded_numbers
from talent_scout.analysis.salary import infer_period, observe, parse_salary_text
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import PayPeriod
from talent_scout.schemas.posting import Posting


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("$120k + 15% bonus", 120_000, 120_000),
        ("$85,000 plus 401(k)", 85_000, 85_000),
        ("$25/hr, 40 hours/week", 25, 25),
        ("$90,000 - 110K", 90_000, 110_000),
        ("₹8-12 LPA", 800_000, 1_200_000),
        ("Rs 50,000 pm", 50_000, 50_000),
        ("9:30 start, $60,000", 60_000, 60_000),
        ("3+ years, $70,000", 70_000, 70_000),
    ],
)
def test_salary_text_ignores_numbers_that_are_not_pay(text, low, high):
    parsed = parse_salary_text(text)
    assert (parsed.low, parsed.high) == (low, high)


def test_implausible_range_is_rejected_not_averaged():
    assert parse_salary_text("$20 - $150,000") is None


def test_high_hourly_looking_value_is_left_unknown_not_annualised():
    assert infer_period(450, "GBP") is PayPeriod.UNKNOWN  # likely a contractor day rate
    assert infer_period(45, "GBP") is PayPeriod.HOUR


def test_predicted_salary_replaced_by_text_pay_is_not_counted_as_excluded():
    p = Posting(id="1", title="x", salary_min=50_000, salary_max=50_000, salary_is_predicted=True)
    ex = PostingExtraction(posting_id="1", salary_text="$70,000 per year")
    out = observe(p, ex, "USD")
    assert out.observation and out.observation.midpoint == 70_000
    assert out.predicted_excluded is False


def test_small_counts_must_be_grounded_unless_they_are_list_sizes():
    allowed = allowed_from([120], [], [])
    assert ungrounded_numbers("Only 3 of 9 postings list pay", allowed) == ["3", "9"]
    assert ungrounded_numbers("the top 3 skills; 5 most requested; in 2026", allowed) == []
    assert ungrounded_numbers("pay of USD 2,050", allowed) == ["2,050"]


def test_sentence_count_ignores_abbreviations():
    assert sentence_count("Strong demand, e.g. SQL and Python. U.S. employers pay well.") == 2


def test_posting_urls_drop_tracking_params():
    p = Posting.from_adzuna(
        {"id": "1", "title": "x", "redirect_url": "https://a.b/details/1?utm_source=APPID&x=1"}
    )
    assert p.url == "https://a.b/details/1?x=1"


def test_market_volume_is_estimated_from_adzuna_total_not_capped_by_the_sample():
    from talent_scout.analysis.aggregate import demand_stats
    from tests.fakes import NOW, make_postings

    relevant = make_postings(120)  # 120 of the 150 fetched were relevant (80%)
    d = demand_stats(relevant, 120, raw_count=150, reported_total=3000, window_days=30, now=NOW)
    assert d.estimated_relevant_total == 2400
    assert round(d.estimated_per_week) == 560
    whole = demand_stats(relevant, 120, raw_count=150, reported_total=140, window_days=30, now=NOW)
    assert (
        whole.estimated_relevant_total is None
    )  # everything was fetched: the sample is the market


def test_exclude_terms_never_drop_grade_words_or_the_role_itself():
    from talent_scout.graph.nodes.plan import _safe_excludes

    got = _safe_excludes(
        ["engineer", "assistant", "vice president", "analyst", "scientist"], "Data Analyst"
    )
    assert got == ["engineer", "scientist"]
