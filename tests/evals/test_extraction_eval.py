"""Per-posting extraction: skills with verbatim evidence, work mode and pay text.

The postings are hand-written so the right answer is unambiguous, and they include traps:
soft skills and degrees that must not be counted, "competitive salary" with no figure,
"not remote" phrasing. All five go to the extraction model in one batch, as in production.
Matching goes through the production canonicaliser (alias table), so "MS Excel" == "Excel".
"""

from __future__ import annotations

import pytest

from talent_scout.analysis.skills import canonical_name, group_key
from talent_scout.config import Thresholds as T
from talent_scout.graph.nodes.analysis import verify
from talent_scout.prompts.analysis import extract_messages
from talent_scout.schemas.analysis import BatchExtraction, PostingExtraction
from talent_scout.schemas.common import PayPeriod, WorkMode
from talent_scout.schemas.posting import Posting
from tests.evals.report import record

pytestmark = pytest.mark.llm

POSTINGS = [
    Posting(
        id="e1",
        title="Data Analyst",
        description=(
            "We are hiring a Data Analyst. Must have strong SQL and Advanced Excel skills; "
            "experience building dashboards in Power BI is a plus. Knowledge of Python (pandas) "
            "preferred. Excellent communication skills and a team player. This is a hybrid role, "
            "3 days a week from our Bangalore office. CTC: ₹8-12 LPA."
        ),
    ),
    Posting(
        id="e2",
        title="Software Engineer",
        description=(
            "Join our platform team as a Software Engineer. You'll build services in Go and "
            "TypeScript, deploy on AWS with Kubernetes and Terraform, and maintain CI/CD "
            "pipelines. 3+ years of experience and a BS in Computer Science required. "
            "Fully remote within the US. Pay: $130,000 - $160,000 per year."
        ),
    ),
    Posting(
        id="e3",
        title="ICU Registered Nurse",
        description=(
            "Registered Nurse needed for our ICU. Requirements: active RN license, BLS and ACLS "
            "certification, experience charting in Epic. Rotating 12-hour shifts, on-site at our "
            "Houston hospital. $45/hour plus shift differential."
        ),
    ),
    Posting(
        id="e4",
        title="Team Member",
        description="Great opportunity at a growing company. Apply today to join a friendly team!",
    ),
    Posting(
        id="e5",
        title="Accountant",
        description=(
            "Accountant for a manufacturing firm. Day-to-day bookkeeping in Tally, GST filing and "
            "bank reconciliation. This role is not remote; you will work from our Pune office. "
            "Competitive salary and benefits."
        ),
    ),
]

# each expected skill is a list of acceptable names (compared after canonicalisation)
EXPECTED = {
    "e1": dict(
        skills=[["SQL"], ["Excel"], ["Power BI"], ["Python"], ["pandas"]],
        work_mode={WorkMode.HYBRID},
        salary=("8-12", None),
    ),
    "e2": dict(
        skills=[["Go"], ["TypeScript"], ["AWS"], ["Kubernetes"], ["Terraform"], ["CI/CD"]],
        work_mode={WorkMode.REMOTE},
        salary=("130,000", PayPeriod.YEAR),
    ),
    "e3": dict(
        skills=[
            ["BLS", "Basic Life Support"],
            ["ACLS", "Advanced Cardiac Life Support"],
            ["Epic", "Epic EHR"],
        ],
        work_mode={WorkMode.ONSITE},
        salary=("45", PayPeriod.HOUR),
    ),
    "e4": dict(skills=[], work_mode={WorkMode.UNKNOWN}, salary=None),
    "e5": dict(
        skills=[
            ["Tally", "Tally ERP"],
            ["GST", "GST filing", "GST compliance"],
            ["bank reconciliation", "reconciliation"],
        ],
        work_mode={WorkMode.ONSITE, WorkMode.UNKNOWN},  # "not remote" + an office: onsite is
        # the better answer, unknown is acceptable; remote is wrong
        salary=None,
    ),
}

# skill names that must never be counted (lowercase substrings)
FORBIDDEN = [
    "communication",
    "team player",
    "friendly",
    "years",
    "degree",
    "bs in",
    "bachelor",
    "computer science",
    "benefits",
]

_RESULT: dict[str, PostingExtraction] = {}


def _extract(router) -> dict[str, PostingExtraction]:
    if not _RESULT:
        res = router.structured(
            BatchExtraction, extract_messages(POSTINGS, T.DESCRIPTION_CHAR_LIMIT), role="extraction"
        )
        for item in res.value.items:
            _RESULT.setdefault(item.posting_id, item)
    return _RESULT


def _key(name: str) -> str:
    return group_key(canonical_name(name) or name)


@pytest.mark.parametrize("posting", POSTINGS, ids=[p.id for p in POSTINGS])
def test_extraction(posting, router):
    item = _extract(router).get(posting.id)
    exp = EXPECTED[posting.id]
    if item is None:
        record("extraction: posting returned", posting.id, False, "missing from model output")
        pytest.fail("posting missing from model output")
    record("extraction: posting returned", posting.id, True)

    # evidence: measured before the verifier drops anything
    verified, drops = verify(item, posting)
    total = len(item.skills) + (item.work_mode is not WorkMode.UNKNOWN) + bool(item.salary_text)
    record(
        "extraction: evidence quoted verbatim",
        posting.id,
        drops == 0,
        f"{drops} of {total} facts had non-verbatim evidence and would be dropped",
    )

    # skills are scored on what survives verification, i.e. what production would count
    got = {_key(s.name) for s in verified.skills}
    missing = [alts[0] for alts in exp["skills"] if not any(_key(a) in got for a in alts)]
    record(
        "extraction: expected skills found",
        posting.id,
        not missing,
        f"missing={missing} got={sorted(got)}",
    )
    bad = sorted(k for k in got for f in FORBIDDEN if f in k)
    record("extraction: no soft skills/degrees", posting.id, not bad, f"forbidden={bad}")

    wm_ok = verified.work_mode in exp["work_mode"]
    record(
        "extraction: work mode",
        posting.id,
        wm_ok,
        f"got={verified.work_mode.value} evidence={verified.work_mode_evidence!r}",
    )

    if exp["salary"] is None:
        sal_ok = verified.salary_text is None
    else:
        needle, period = exp["salary"]
        sal_ok = (
            bool(verified.salary_text)
            and needle in verified.salary_text
            and (period is None or verified.salary_period == period)
        )
    record(
        "extraction: pay text",
        posting.id,
        sal_ok,
        f"got={verified.salary_text!r} period={verified.salary_period.value}",
    )

    assert not missing, f"missing skills {missing}; got {sorted(got)}"
    assert not bad, f"counted non-skills {bad}"
    assert wm_ok, f"work mode {verified.work_mode}"
    assert sal_ok, f"pay text {verified.salary_text!r} / {verified.salary_period}"
