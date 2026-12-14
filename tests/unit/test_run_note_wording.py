"""Wording seen in the 2026-12-14 (.14) samples.

- "0 job-board salary estimates were excluded": a zero count is not a finding, so the pay
  disclosure insight leaves the clause (and the fact the brief writer is given) out.
- The run notes listed each model twice, once as "<model> (cached)".
"""

from __future__ import annotations

from talent_scout.analysis.aggregate import demand_stats
from talent_scout.graph.nodes.brief import distinct_models
from tests.fakes import NOW, make_postings
from tests.unit.test_estimate_and_columns import grounded, insights_of, market, no_salary


def _pay_insight(predicted_excluded: int):
    relevant = make_postings(40)
    d = demand_stats(relevant, 40, raw_count=40, reported_total=None, window_days=30, now=NOW)
    salary = no_salary(analysed=40).model_copy(
        update={
            "disclosed_postings": 5,
            "pay_stated_postings": 6,
            "disclosure_share": 6 / 40,
            "predicted_excluded": predicted_excluded,
        }
    )
    got = insights_of(market(d, coverage=40, salary=salary), [p.id for p in relevant])
    return got["pay_disclosure"]


def test_pay_disclosure_omits_a_zero_count_of_excluded_estimates():
    pay = _pay_insight(0)
    assert "estimate" not in pay.default_text
    assert pay.default_text.endswith("disclose pay.")
    assert "predicted_excluded" not in pay.facts  # the brief writer is not handed the 0
    assert grounded(pay)


def test_pay_disclosure_names_excluded_estimates_when_there_are_some():
    pay = _pay_insight(188)
    assert "188 job-board salary estimates were excluded." in pay.default_text
    assert pay.facts["predicted_excluded"] == "188"
    assert grounded(pay)


def test_each_model_is_listed_once_in_the_run_notes():
    labels = [
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-120b (cached)",
        "groq/openai/gpt-oss-20b (cached)",
        "groq/openai/gpt-oss-20b (cached)",
        "nvidia/nemotron",
        "groq/openai/gpt-oss-120b",
    ]
    assert distinct_models(labels) == [
        "groq/openai/gpt-oss-120b",
        "groq/openai/gpt-oss-20b (cached)",  # every answer came from the cache: keeps the mark
        "nvidia/nemotron",
    ]
    assert distinct_models([]) == []
