"""Does the agent ask exactly when it should? Runs the real intake + assess_clarity nodes.

Labels follow the written policy in prompts/request.py (CLARITY_SYSTEM), not taste:
- ask about the role only when it spans unrelated occupations;
- ask about the location when it is missing, a bare US state, a multi-country place name, or an
  unsupported country;
- never ask about seniority or currency (the code filters those anyway).
A case passes when every expected field is asked and, for clear requests, nothing is asked.
Extra questions on an ambiguous request are reported in the detail but not counted as failures.
"""

from __future__ import annotations

import pytest

from talent_scout.graph.nodes.intake import assess_clarity, intake
from talent_scout.schemas.request import QAPair
from tests.evals.report import record

pytestmark = pytest.mark.llm

# (request, fields that must be asked (empty = must ask nothing), expected country or None)
CASES = [
    ("Data Analyst, Bangalore", set(), "in"),
    ("Data Analyst, Hyderabad", set(), "in"),
    ("Senior Data Scientist, Berlin", set(), "de"),
    ("Registered Nurse, Toronto", set(), "ca"),
    ("Software Engineer, London", set(), "gb"),
    ("Java Developer, Austin TX", set(), "us"),
    ("Head of Growth at a fintech, Sydney", set(), "au"),
    ("Accountant, Pune, show salaries in USD", set(), "in"),
    ("Engineer, Texas", {"role", "location"}, "us"),
    ("Analyst, New York City", {"role"}, "us"),
    ("Manager, Mumbai", {"role"}, "in"),
    ("Consultant, Singapore", {"role"}, "sg"),
    ("Truck Driver, California", {"location"}, "us"),
    ("Nurse, Springfield", {"location"}, None),
    ("Accountant, Cambridge", {"location"}, None),
    ("Python Developer", {"location"}, None),
]


@pytest.mark.parametrize(("raw", "expected", "country"), CASES, ids=[c[0] for c in CASES])
def test_clarity_decision(raw, expected, country, runtime):
    state = {"raw_request": raw, "clarify_rounds": 0, "qa_log": []}
    state.update(intake(state, runtime))
    out = assess_clarity(state, runtime)
    asked = {q.field for q in out["pending_questions"]}
    req = state["request"]

    decision_ok = expected <= asked if expected else not asked
    detail = f"asked={sorted(asked) or 'nothing'} expected={sorted(expected) or 'nothing'}"
    if asked - expected and expected:
        detail += f" (extra: {sorted(asked - expected)})"
    detail += " | " + " / ".join(q.question for q in out["pending_questions"])
    record("clarity: ask-or-skip decision", raw, decision_ok, detail)

    country_ok = req.country == country
    record("intake: country parsed", raw, country_ok, f"got={req.country} expected={country}")

    assert decision_ok, detail
    assert country_ok, f"country {req.country!r} != {country!r}"


# A vague answer must trigger one narrower follow-up; a deliberately broad answer must be accepted.
FOLLOW_UPS = [
    ("vague role answer is re-asked", "role", "What kind of engineer?", "not sure", True),
    (
        "broad location answer is accepted",
        "location",
        "Whole of Texas, or one city?",
        "the whole state is fine",
        False,
    ),
]


@pytest.mark.parametrize(
    ("name", "field", "question", "answer", "should_reask"),
    FOLLOW_UPS,
    ids=[f[0] for f in FOLLOW_UPS],
)
def test_follow_up_policy(name, field, question, answer, should_reask, runtime):
    raw = "Software Engineer, Texas" if field == "location" else "Engineer, Austin"
    state = {"raw_request": raw, "clarify_rounds": 1}
    state.update(intake(state, runtime))
    state["qa_log"] = [QAPair(round=1, question_id="r1_q1", question=question, answer=answer)]
    out = assess_clarity(state, runtime)
    asked = {q.field for q in out["pending_questions"]}
    ok = (field in asked) == should_reask
    detail = f"asked={sorted(asked) or 'nothing'}; re-ask {field} expected={should_reask}"
    record("clarity: follow-up policy", name, ok, detail)
    assert ok, detail
