"""Whole-graph runs with the live LLM and a fixed, offline postings pool.

Live Adzuna data changes daily, so it can't be the basis of a repeatable check. Here every LLM
step is real but the postings are the deterministic synthetic pool from tests/fakes.py, so the
stats the brief must quote are known. What is measured:
- the clear request finishes without a pause; the ambiguous one pauses, resumes, finishes;
- whether the LLM-written brief passed validation on the first attempt, needed the retry, or
  fell back to the template (the validator's first-attempt errors are captured from the stream);
- evidence quotes dropped by the verifier, failed batches, and run warnings.
"""

from __future__ import annotations

import uuid

import pytest
from langgraph.types import Command

from talent_scout.graph.builder import build_graph, memory_persistence
from talent_scout.graph.context import ScoutContext
from tests.evals.report import record
from tests.fakes import NOW, FakeJobs, make_postings

pytestmark = pytest.mark.llm

ANSWERS = {"role": "Software engineer", "location": "Austin"}


def _run(router, raw: str, pool, max_rounds: int = 3):
    graph = build_graph(*memory_persistence())
    context = ScoutContext(
        llm=router,
        jobs=FakeJobs(pool),
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=False,
    )
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 100}
    validations: list[list[str]] = []
    pauses: list[dict] = []
    payload = {"raw_request": raw, "user_id": "eval"}
    for _ in range(max_rounds):
        for chunk in graph.stream(payload, config, context=context, stream_mode="updates"):
            if "validate_brief" in chunk:
                validations.append(list((chunk["validate_brief"] or {}).get("brief_errors", [])))
        snap = graph.get_state(config)
        if not snap.interrupts:
            break
        ask = snap.interrupts[0].value
        pauses.append(ask)
        payload = Command(
            resume={
                q["id"]: ANSWERS.get(q["field"], q["default_assumption"]) for q in ask["questions"]
            }
        )
    return graph.get_state(config).values, validations, pauses


def _score(name: str, values: dict, validations: list[list[str]]) -> None:
    brief = values.get("brief")
    record(
        "e2e: run finished with a brief",
        name,
        brief is not None,
        f"abort={values.get('abort_reason')}",
    )
    assert brief is not None, values.get("abort_reason")
    generation = brief.run_notes.brief_generation
    first_ok = bool(validations) and not validations[0]
    record(
        "e2e: brief valid on first LLM attempt",
        name,
        first_ok,
        f"first-attempt errors: {validations[0] if validations else 'no validation ran'}",
    )
    record(
        "e2e: brief LLM-written (not template)",
        name,
        generation == "llm",
        f"generation={generation}, attempts={values.get('brief_attempts')}",
    )
    record(
        "e2e: no failed analysis batches",
        name,
        not values.get("batch_failures"),
        "; ".join(values.get("batch_failures") or []) or "none",
    )
    analysed = len(values.get("analysis_ids") or [])
    drops = values.get("evidence_drops") or 0
    record(
        "e2e: evidence drops (info)",
        name,
        True,
        f"{drops} extracted facts dropped for non-verbatim evidence over {analysed} postings",
    )
    record("e2e: warnings (info)", name, True, "; ".join(values.get("warnings") or []) or "none")


def test_clear_request(router):
    pool = make_postings(80)  # Data Analyst postings in Bangalore
    values, validations, pauses = _run(router, "Data Analyst, Bangalore", lambda w, a: pool)
    record(
        "e2e: clear request not paused",
        "Data Analyst, Bangalore",
        not pauses,
        f"questions: {[q['question'] for p in pauses for q in p['questions']]}",
    )
    _score("Data Analyst, Bangalore", values, validations)
    assert not pauses
    assert values["brief"].run_notes.brief_generation == "llm"


def test_ambiguous_request(router):
    pool = make_postings(
        80, prefix="t", title="Software Engineer", area=("US", "Texas", "Travis County", "Austin")
    )
    values, validations, pauses = _run(router, "Engineer, Texas", lambda w, a: pool)
    asked = sorted({q["field"] for p in pauses for q in p["questions"]})
    record(
        "e2e: ambiguous request paused for the role",
        "Engineer, Texas",
        "role" in asked,
        f"fields asked: {asked}",
    )
    _score("Engineer, Texas", values, validations)
    assert "role" in asked
    assert "software" in values["resolved"].role.lower()
