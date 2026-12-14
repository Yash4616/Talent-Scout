"""Regression tests for problems found by reviewing real runs: skill quality, relevance
matching, grounding, salary parsing, template length, log hygiene, trimming, US city regions,
blank variants and rounding. One block per problem."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from talent_scout.analysis.confidence import proportion_confidence
from talent_scout.analysis.grounding import (
    allowed_from,
    sentence_count,
    ungrounded_numbers,
    wrong_currencies,
)
from talent_scout.analysis.insights import fmt_money, round_money
from talent_scout.analysis.salary import parse_salary_text
from talent_scout.analysis.skills import count_skills, mentioned_in, repeats_role
from talent_scout.graph.nodes.analysis import verify
from talent_scout.graph.nodes.brief import NO_DETAIL_SENTENCE, _two_or_three_sentences
from talent_scout.graph.nodes.process import _align
from talent_scout.schemas.analysis import PostingExtraction, SkillMention, TitleJudgement
from talent_scout.schemas.common import Confidence, PayPeriod, WorkMode
from talent_scout.schemas.plan import PlanEdit, SearchPlan, SearchPlanDraft
from talent_scout.tools.adzuna import search_plan
from tests.fakes import FakeJobs, make_postings


# ---- skill quality ------------------------------------------------------------------
def test_skill_must_be_named_in_its_own_evidence():
    assert mentioned_in("Power BI", "PowerBI dashboards")
    assert mentioned_in("Kubernetes", "k8s clusters")  # alias
    assert mentioned_in("financial modelling", "build financial models")  # word stems
    assert not mentioned_in("Power BI", "BI tools")
    assert not mentioned_in("R", "reporting")  # short names must be whole words


def test_short_names_with_inner_punctuation_are_whole_words():
    # "GD&T" quoted exactly was rejected: the word split read it as "gd" and "t"
    assert mentioned_in("GD&T", "produce drawings with GD&T,")
    assert mentioned_in("P&L", "own the P&L")
    assert mentioned_in("R&D", "(R&D)")
    assert mentioned_in("R", "Python/R")  # slash-joined short names still split
    assert not mentioned_in("GD&T", "GD and T drawings")
    assert not mentioned_in("P&L", "plans")  # still whole words, not substrings


def test_verify_drops_pay_text_without_a_figure():
    posting = make_postings(1)[0].model_copy(
        update={"description": "Competitive package. Pay: $45/hour plus shift differential."}
    )
    no_figure = PostingExtraction(posting_id=posting.id, salary_text="Competitive package.")
    checked, drops = verify(no_figure, posting)
    assert checked.salary_text is None and drops == 1
    with_figure = PostingExtraction(posting_id=posting.id, salary_text="$45/hour")
    checked, drops = verify(with_figure, posting)
    assert checked.salary_text == "$45/hour" and drops == 0


def test_verify_drops_claims_their_quotes_do_not_support():
    posting = make_postings(1)[0].model_copy(
        update={"description": "Use BI tools daily. Hybrid working available."}
    )
    item = PostingExtraction(
        posting_id=posting.id,
        skills=[SkillMention(name="Power BI", evidence="BI tools")],
        work_mode=WorkMode.REMOTE,
        work_mode_evidence="Hybrid working available",
    )
    checked, drops = verify(item, posting)
    assert checked.skills == [] and checked.work_mode is WorkMode.UNKNOWN and drops == 2


def test_skills_restating_the_role_or_mentioned_rarely_are_not_reported():
    assert repeats_role("Data Analysis", "Data Analyst")
    assert repeats_role("Software Engineering", "Software Engineer")
    assert not repeats_role("SQL", "Data Analyst")
    exs = [
        PostingExtraction(
            posting_id=str(i),
            skills=[SkillMention(name="SQL", evidence="SQL")]
            + ([SkillMention(name="Data Analysis", evidence="data analysis")] if i < 5 else [])
            + ([SkillMention(name="Looker", evidence="Looker")] if i < 2 else []),
        )
        for i in range(6)
    ]
    names = [s.skill for s in count_skills(exs, 6, role="Data Analyst", min_postings=3)]
    assert names == ["SQL"]


def test_skill_confidence_needs_enough_mentions():
    # 4 of 200: a tight interval, but still only four mentions
    assert proportion_confidence(4, 200, min_k_high=15, min_k_medium=5)[0] is Confidence.LOW
    assert proportion_confidence(4, 200)[0] is Confidence.HIGH  # other shares: unchanged


# ---- relevance verdicts are matched by title, not position ------------------------------
def test_relevance_verdicts_follow_the_echoed_title():
    display = ["Data Analyst", "Data Engineer", "BI Analyst"]
    one_based = [
        TitleJudgement(index=1, title="Data Analyst", relevant=True, reason="r"),
        TitleJudgement(index=2, title="Data Engineer", relevant=False, reason="r"),
        TitleJudgement(index=3, title="BI Analyst", relevant=True, reason="r"),
    ]
    aligned = _align(one_based, display)
    assert aligned[1].title == "Data Engineer" and aligned[1].relevant is False
    assert aligned[0].relevant and aligned[2].relevant
    wrong = [TitleJudgement(index=0, title="Something else", relevant=False, reason="r")]
    assert _align(wrong, display) == {}  # mismatched verdict dropped, title kept unverified


# ---- grounding -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "95% of postings require SQL",  # "95" only as "95% CI"
        "75 employers are hiring",  # 25/50/75 only next to "percentile"
        "SQL appears in 42 postings",  # a 42% share does not license a count of 42
        "About 2050 postings",  # not a year without "in/since..."
        "7 employers",  # 7 only as "7 days"
    ],
)
def test_structural_and_cross_pool_numbers_are_not_free_passes(text):
    allowed = allowed_from([120, 45, 30, 850000], [0.42, 0.18], [])
    assert ungrounded_numbers(text, allowed)


@pytest.mark.parametrize(
    "text",
    [
        "the 25th-75th percentile range",
        "the middle 50% between INR 790,000 and INR 890,000",
        "posted in the last 7 days",
        "in 2026, 42% ask for SQL",
    ],
)
def test_definitional_numbers_in_context_still_pass(text):
    allowed = allowed_from([790000, 890000], [0.42], [])
    assert ungrounded_numbers(text, allowed) == []


def test_other_currencies_and_rs_abbreviation():
    assert wrong_currencies("USD 850k, about INR 850,000", "INR") == ["USD"]
    assert sentence_count("Rs. 8.5 lakh is the median. Demand is strong.") == 2


# ---- salary parsing ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "currency", "low", "high", "period"),
    [
        ("€50.000 - €60.000", "EUR", 50_000, 60_000, PayPeriod.UNKNOWN),
        ("€3.500 brutto monatlich", "EUR", 3_500, 3_500, PayPeriod.MONTH),
        ("45 000 zł", "PLN", 45_000, 45_000, PayPeriod.UNKNOWN),
        ("CHF 120'000", "CHF", 120_000, 120_000, PayPeriod.UNKNOWN),
        ("3-5 years, 8 LPA", "INR", 800_000, 800_000, PayPeriod.YEAR),
        ("up to 15 LPA, 3-5 yrs", "INR", 1_500_000, 1_500_000, PayPeriod.YEAR),
        ("₹6,00,000 per annum, shift 2 pm to 11 pm", "INR", 600_000, 600_000, PayPeriod.YEAR),
        ("$100,000 per year, 40 hours per week", "USD", 100_000, 100_000, PayPeriod.YEAR),
        ("Rs.50,000 pm", "INR", 50_000, 50_000, PayPeriod.MONTH),
    ],
)
def test_salary_formats_from_real_postings(text, currency, low, high, period):
    p = parse_salary_text(text, currency)
    assert p is not None and (p.low, p.high, p.period) == (low, high, period)


def test_pay_in_another_currency_is_not_counted_as_local_pay():
    assert parse_salary_text("$120k", "INR") is None
    assert parse_salary_text("$120k", "CAD") is not None  # "$" is the local dollar there


# ---- template summary length ---------------------------------------------------------------
def test_template_summary_is_always_two_or_three_sentences():
    one = _two_or_three_sentences(["0 relevant postings were found."])
    assert sentence_count(one) == 2 and one.endswith(NO_DETAIL_SENTENCE)
    many = _two_or_three_sentences(["A one. A two.", "B one.", "C one.", "D one."])
    assert sentence_count(many) == 3


# ---- no key in logs ------------------------------------------------------------------------
def test_http_client_request_urls_are_not_logged_at_info():
    import talent_scout.tools.adzuna  # noqa: F401  (sets the levels on import)

    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING


# ---- an over-long LLM answer is trimmed, not rejected ---------------------------------------
def test_llm_lists_are_trimmed_and_numbers_clamped():
    ex = PostingExtraction(
        posting_id="1", skills=[{"name": f"s{i}", "evidence": "x"} for i in range(30)]
    )
    assert len(ex.skills) == 25
    d = SearchPlanDraft(
        title_variants=list("abcdefg"), max_days_old=200, target_postings=5, rationale="r"
    )
    assert len(d.title_variants) == 5 and d.max_days_old == 90 and d.target_postings == 30


# ---- region sent with ambiguous US city names ----------------------------------------------
def test_region_qualified_city_falls_back_to_bare_city_when_unknown():
    plan = SearchPlan(
        title_variants=["nurse"], country_code="us", where="Springfield", where_qualifier="Illinois"
    )
    assert plan.query_where == "Springfield, Illinois"

    class Jobs(FakeJobs):
        def search(self, **kw):
            res = super().search(**kw)
            if kw["where"] == "Springfield, Illinois":
                res.postings, res.total_available = [], 0
            return res

    jobs = Jobs({"nurse": make_postings(3, title="Nurse")})
    result = search_plan(jobs, plan, "nurse", 50)
    assert [c["where"] for c in jobs.calls] == ["Springfield, Illinois", "Springfield"]
    assert len(result.postings) == 3


# ---- blank variants -------------------------------------------------------------------------
def test_plan_with_only_blank_variants_is_rejected():
    plan = SearchPlan(title_variants=["data analyst"], country_code="in", where="Delhi")
    edit = PlanEdit(title_variants=["  "])
    with pytest.raises(ValidationError):
        SearchPlan.model_validate({**plan.model_dump(), **edit.model_dump(exclude_unset=True)})


# ---- one rounding rule for text and band ----------------------------------------------------
def test_money_is_rounded_half_up_everywhere():
    assert round_money(1_162_500) == 1_163_000
    assert fmt_money(1_162_500, "INR") == "INR 1,163,000"
    assert round_money(4_500.4) == 4_500
