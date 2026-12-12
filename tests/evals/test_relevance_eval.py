"""Title relevance judgements (the gate before "enough postings?").

In production, titles that plainly contain a searched variant are accepted by code before the
LLM sees anything; this eval sends every title to the LLM so the judgement itself is measured.
Titles are sent per role in one numbered batch, exactly as process_postings does.
Labels follow RELEVANCE_SYSTEM in prompts/search.py. Debatable titles are deliberately left out.
"""

from __future__ import annotations

import pytest

from talent_scout.prompts.search import relevance_messages
from talent_scout.schemas.analysis import TitleRelevanceBatch
from tests.evals.report import record

pytestmark = pytest.mark.llm

GROUPS: dict[tuple[str, str | None], list[tuple[str, bool]]] = {
    ("Data Analyst", None): [
        ("Senior Data Analyst", True),
        ("Data Analyst II", True),
        ("Healthcare Data Analyst", True),
        ("Data Analyst - Marketing", True),
        ("Data Entry Operator", False),
        ("Data Engineer", False),
        ("Data Scientist", False),
        ("Financial Analyst", False),
        ("Data Analyst Intern", False),
    ],
    ("Software Engineer", None): [
        ("Backend Software Engineer", True),
        ("Software Development Engineer II", True),
        ("Senior Software Engineer - Payments", True),
        ("Civil Engineer", False),
        ("Mechanical Design Engineer", False),
        ("Engineering Manager", False),
    ],
    ("Registered Nurse", None): [
        ("RN - ICU", True),
        ("Registered Nurse - Med/Surg", True),
        ("Travel Registered Nurse", True),
        ("Certified Nursing Assistant", False),
        ("Licensed Practical Nurse", False),
        ("Nurse Practitioner", False),
    ],
    ("Data Analyst", "senior"): [
        ("Senior Data Analyst", True),
        ("Data Analyst", True),  # no level stated -> relevant
        ("Junior Data Analyst", False),
        ("Graduate Data Analyst", False),
    ],
}

CASES = [
    (role, seniority, title, expected)
    for (role, seniority), titles in GROUPS.items()
    for title, expected in titles
]


_VERDICTS: dict[tuple[str, str | None], dict[int, tuple[bool, str]]] = {}


def _judge(router, role: str, seniority: str | None) -> dict[int, tuple[bool, str]]:
    """One LLM call per role group, shared by that group's test cases."""
    if (role, seniority) in _VERDICTS:
        return _VERDICTS[(role, seniority)]
    titles = [t for t, _ in GROUPS[(role, seniority)]]
    res = router.structured(
        TitleRelevanceBatch, relevance_messages(role, seniority, titles), role="extraction"
    )
    verdicts = {j.index: (j.relevant, j.reason) for j in res.value.judgements}
    _VERDICTS[(role, seniority)] = verdicts
    return verdicts


@pytest.mark.parametrize(
    ("role", "seniority", "title", "expected"),
    CASES,
    ids=[f"{c[0]}[{c[1] or 'any'}]: {c[2]}" for c in CASES],
)
def test_title_relevance(role, seniority, title, expected, router):
    index = [t for t, _ in GROUPS[(role, seniority)]].index(title)
    verdict = _judge(router, role, seniority).get(index)
    case = f"{role} [{seniority or 'any'}] <- {title}"
    if verdict is None:
        record("relevance: title judgement", case, False, "no judgement returned for this index")
        pytest.fail("no judgement returned for this index")
    got, reason = verdict
    ok = got == expected
    record("relevance: title judgement", case, ok, f"got={got} expected={expected} ({reason})")
    assert ok, f"got {got}, expected {expected}: {reason}"
