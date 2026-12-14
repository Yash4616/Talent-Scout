"""Regression test for a problem seen in the 2026-12-14 live evals:

- "Data Analyst Intern" was accepted for a Data Analyst request although the prompt excludes
  internships.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes.process import process_postings
from talent_scout.schemas.analysis import TitleRelevanceBatch
from talent_scout.schemas.common import Seniority
from talent_scout.schemas.plan import SearchPlan
from tests.fakes import FakeJobs, ScriptedLLM, _human_text, make_postings
from tests.unit.test_sample_run_fixes import resolved


def _judge_all_relevant(messages):
    lines = re.findall(r"^(\d+)\. (.*)$", _human_text(messages), re.M)
    return TitleRelevanceBatch(
        judgements=[
            {"index": int(i), "title": t, "relevant": True, "reason": "ok"} for i, t in lines
        ]
    )


def _no_llm(messages):
    raise AssertionError("no title here needs the relevance model")


def _process(titles, seniority=None, role="Data Analyst", judge=_no_llm):
    postings = [
        p.model_copy(update={"title": t, "location_area": ["US", "Texas", "Austin"]})
        for p, t in zip(make_postings(len(titles)), titles, strict=True)
    ]
    state = {
        "plan": SearchPlan(
            title_variants=[role.lower()], country_code="us", where="Austin", title_only=True
        ),
        "resolved": resolved(role=role, seniority=seniority),
        "postings": {p.id: p for p in postings},
    }

    llm = ScriptedLLM({TitleRelevanceBatch: judge})
    runtime = SimpleNamespace(context=ScoutContext(llm=llm, jobs=FakeJobs({})))
    return process_postings(state, runtime), postings


def test_internships_are_excluded_by_code_unless_requested():
    out, postings = _process(["Data Analyst", "Data Analyst Intern", "Data Analyst Internship"])
    assert out["relevant_ids"] == [postings[0].id]
    assert out["excluded"][postings[1].id] == "internship (not requested)"
    assert out["excluded"][postings[2].id] == "internship (not requested)"


def test_internships_are_kept_when_intern_level_was_requested():
    out, postings = _process(
        ["Data Analyst Intern"], seniority=Seniority.INTERN, judge=_judge_all_relevant
    )
    assert out["relevant_ids"] == [postings[0].id]


def test_internal_auditor_is_not_an_internship():
    # "Internal" shares letters with "intern" but is a different word.
    out, _ = _process(["Internal Data Analyst"])
    assert not any(r == "internship (not requested)" for r in out["excluded"].values())
