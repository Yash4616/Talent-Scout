"""Items listed in brackets after a credited skill, read from the model's own quote.

Live evals on prompt .15: the extraction model quoted "Excel (VLOOKUP, pivot tables)" and
"Python (pandas)" as evidence for the head term only. Two prompt wordings did not change that,
so the listed items are taken from that same quote, with qualifiers filtered out.
"""

from __future__ import annotations

import pytest

from talent_scout.analysis.skills import bracket_items
from talent_scout.graph.nodes.analysis import verify
from talent_scout.schemas.analysis import PostingExtraction, SkillMention
from talent_scout.schemas.posting import Posting


@pytest.mark.parametrize(
    ("name", "quote", "expected"),
    [
        ("Excel", "Excel (VLOOKUP, pivot tables)", ["VLOOKUP", "pivot tables"]),
        ("Revit", "Revit (Dynamo / Navisworks)", ["Dynamo", "Navisworks"]),
        ("Java", "Java (e.g. Spring Boot or Quarkus)", ["Spring Boot", "Quarkus"]),
        ("Python", "Knowledge of Python (pandas) preferred", ["pandas"]),
        # qualifiers are not skills
        ("SQL", "SQL (3+ years)", []),
        ("Java", "Java (preferred)", []),
        ("Tableau", "Tableau (or equivalent)", []),
        ("Python", "Python (advanced)", []),
        # a bracket that does not follow the credited skill is not its list
        ("SQL", "SQL and reporting (weekly, monthly)", []),
        ("Developer", "Developer (m/w/d)", []),
        # the item repeating the skill itself is not new
        ("Power BI", "Power BI (PowerBI)", []),
    ],
)
def test_bracket_items(name, quote, expected):
    assert bracket_items(name, quote) == expected


def test_verify_adds_listed_items_with_the_same_quote_and_no_duplicates():
    posting = Posting(
        id="p1",
        title="Billing Analyst",
        description="Advanced Excel (VLOOKUP, pivot tables) and SQL required.",
    )
    item = PostingExtraction(
        posting_id="p1",
        skills=[
            SkillMention(name="Excel", evidence="Excel (VLOOKUP, pivot tables)"),
            SkillMention(name="VLOOKUP", evidence="VLOOKUP"),  # already credited: not doubled
            SkillMention(name="SQL", evidence="SQL required"),
        ],
    )
    out, drops = verify(item, posting)
    names = [s.name for s in out.skills]
    assert drops == 0
    assert names == ["Excel", "VLOOKUP", "SQL", "pivot tables"]
    assert out.skills[-1].evidence == "Excel (VLOOKUP, pivot tables)"


def test_verify_never_adds_items_from_a_quote_it_dropped():
    posting = Posting(id="p1", title="Analyst", description="Excel skills needed.")
    item = PostingExtraction(
        posting_id="p1",
        skills=[SkillMention(name="Excel", evidence="Excel (VLOOKUP, pivot tables)")],
    )
    out, drops = verify(item, posting)
    assert out.skills == [] and drops == 1  # not verbatim: neither Excel nor its list is kept
