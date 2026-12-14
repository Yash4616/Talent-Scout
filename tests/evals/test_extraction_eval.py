"""Per-posting extraction: skills with verbatim evidence, work mode and pay text.

The postings are hand-written so the right answer is unambiguous, and they include traps:
soft skills and degrees that must not be counted, "competitive salary" with no figure,
"not remote" phrasing. All five go to the extraction model in one batch, as in production.
Matching goes through the production canonicaliser (alias table), so "MS Excel" == "Excel".

HELD_OUT is a second batch, written after the prompt had been tuned on the first, in other
domains (warehouse, marketing, mechanical engineering, medical billing). It has the same kinds
of challenge (a tool in brackets or a slash list, a practice written as an acronym, a named
procedure of the trade) and an employer blurb whose credentials, awards and in-house
programmes must not be counted. Its results are reported under "(held-out)" suites, so a
prompt change that only fits the first batch shows up as a held-out miss.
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
from tests.evals.report import record as _record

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

HELD_OUT = [
    Posting(
        id="h1",
        title="Warehouse Shift Supervisor",
        description=(
            "Shift Supervisor for our Leeds distribution centre. You will run inbound and outbound "
            "shifts in our WMS (Manhattan SCALE), carry out cycle counting and keep FIFO stock "
            "rotation. Working knowledge of 5S is desirable. Founded in 1998, we are a certified "
            "Top Employer and proud winner of the National Logistics Excellence Award; our "
            "'Safe Hands' programme supports every new starter. On-site role. £32,000 per year."
        ),
    ),
    Posting(
        id="h2",
        title="Performance Marketing Specialist",
        description=(
            "Run paid campaigns across Google Ads and Meta Ads, track results in analytics tools "
            "(GA4, Looker Studio) and own our SEO and CRO experiments. Familiarity with "
            "HubSpot/Marketo is a plus. We want a creative mindset and a positive attitude. We are "
            "a certified B Corp, voted Best Agency to Work For, and our Growth Loop framework "
            "shapes everything we do. Fully remote within Germany. EUR 55,000-65,000 per year."
        ),
    ),
    Posting(
        id="h3",
        title="Mechanical Design Engineer",
        description=(
            "Design machined and sheet-metal parts in SolidWorks, produce drawings with GD&T, run "
            "FEA (ANSYS) on load-bearing assemblies and lead DFMEA reviews. Exposure to PLM tools "
            "such as Windchill or Teamcenter preferred. Our plant is ISO 9001 and IATF 16949 "
            "certified and has won the Supplier of the Year award three times. Hybrid working, "
            "3 days a week at our Coventry plant. Competitive package."
        ),
    ),
    Posting(
        id="h4",
        title="Medical Billing Specialist",
        description=(
            "Medical Billing Specialist for a multi-specialty clinic. Assign ICD-10 and CPT codes, "
            "submit claims in athenahealth, and handle denial management and prior "
            "authorizations. Working knowledge of Excel (VLOOKUP, pivot tables) needed. We are a "
            "Joint Commission accredited, 5-star rated practice built on our own Patient First "
            "care model. On-site in Phoenix, $22-$26 per hour."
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
    # held-out; "forbidden" adds case-specific names that must not be counted (employer blurb)
    "h1": dict(
        skills=[
            ["Manhattan SCALE", "Manhattan", "Manhattan WMS"],
            ["cycle counting", "cycle count"],
            ["FIFO", "FIFO stock rotation"],
            ["5S"],
        ],
        work_mode={WorkMode.ONSITE},
        salary=("32,000", PayPeriod.YEAR),
        forbidden=["top employer", "excellence award", "safe hands"],
    ),
    "h2": dict(
        skills=[
            ["Google Ads"],
            ["Meta Ads", "Meta"],
            ["GA4", "Google Analytics 4", "Google Analytics"],
            ["Looker Studio"],
            ["SEO", "search engine optimisation", "search engine optimization"],
            ["CRO", "conversion rate optimisation", "conversion rate optimization"],
            ["HubSpot"],
            ["Marketo"],
        ],
        work_mode={WorkMode.REMOTE},
        salary=("55,000", PayPeriod.YEAR),
        forbidden=["b corp", "best agency", "growth loop", "mindset", "attitude"],
    ),
    "h3": dict(
        skills=[
            ["SolidWorks"],
            ["GD&T", "geometric dimensioning and tolerancing"],
            ["FEA", "finite element analysis"],
            ["ANSYS"],
            ["DFMEA", "FMEA", "design FMEA"],
            ["Windchill"],
            ["Teamcenter"],
        ],
        work_mode={WorkMode.HYBRID},
        salary=None,
        forbidden=["iso 9001", "iso9001", "iatf", "supplier of the year"],
    ),
    "h4": dict(
        skills=[
            ["ICD-10", "ICD-10 coding", "ICD10"],
            ["CPT", "CPT coding", "CPT codes"],
            ["athenahealth", "athenaOne"],
            ["denial management"],
            ["prior authorization", "prior authorizations", "prior authorisation"],
            ["Excel"],
            ["VLOOKUP"],
            ["pivot tables", "pivot table"],
        ],
        work_mode={WorkMode.ONSITE},
        salary=("22", PayPeriod.HOUR),
        forbidden=["joint commission", "5-star", "5 star", "patient first"],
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

BATCHES = {"original": POSTINGS, "held-out": HELD_OUT}
CASES = [(batch, p) for batch, postings in BATCHES.items() for p in postings]

_RESULT: dict[str, dict[str, PostingExtraction]] = {}


def _extract(router, batch: str) -> dict[str, PostingExtraction]:
    """One LLM call per batch, shared by that batch's test cases."""
    if batch not in _RESULT:
        res = router.structured(
            BatchExtraction,
            extract_messages(BATCHES[batch], T.DESCRIPTION_CHAR_LIMIT),
            role="extraction",
        )
        items: dict[str, PostingExtraction] = {}
        for item in res.value.items:
            items.setdefault(item.posting_id, item)
        _RESULT[batch] = items
    return _RESULT[batch]


def _dropped(item: PostingExtraction, verified: PostingExtraction) -> list[str]:
    """What the verifier removed, with the model's quote, so a miss can be diagnosed."""
    kept = {id(s) for s in verified.skills}
    out = [f"skill {s.name!r} <- {s.evidence!r}" for s in item.skills if id(s) not in kept]
    if item.work_mode is not verified.work_mode:
        out.append(f"work_mode {item.work_mode.value} <- {item.work_mode_evidence!r}")
    if item.salary_text and not verified.salary_text:
        out.append(f"salary {item.salary_text!r}")
    return out


def _key(name: str) -> str:
    return group_key(canonical_name(name) or name)


@pytest.mark.parametrize(("batch", "posting"), CASES, ids=[f"{b}-{p.id}" for b, p in CASES])
def test_extraction(batch, posting, router):
    suite = "extraction" if batch == "original" else "extraction (held-out)"

    def record(name: str, case: str, passed: bool, detail: str = "") -> None:
        _record(f"{suite}: {name}", case, passed, detail)

    item = _extract(router, batch).get(posting.id)
    exp = EXPECTED[posting.id]
    if item is None:
        record("posting returned", posting.id, False, "missing from model output")
        pytest.fail("posting missing from model output")
    record("posting returned", posting.id, True)

    # evidence: measured before the verifier drops anything
    verified, drops = verify(item, posting)
    total = len(item.skills) + (item.work_mode is not WorkMode.UNKNOWN) + bool(item.salary_text)
    record(
        "evidence quoted verbatim",
        posting.id,
        drops == 0,
        f"{drops} of {total} facts failed the evidence check (quote not verbatim, or it does "
        f"not state the claim) and would be dropped: "
        f"{_dropped(item, verified)}",
    )

    # skills are scored on what survives verification, i.e. what production would count
    got = {_key(s.name) for s in verified.skills}
    missing = [alts[0] for alts in exp["skills"] if not any(_key(a) in got for a in alts)]
    raw = [f"{s.name} <- {s.evidence!r}" for s in item.skills]
    record(
        "expected skills found",
        posting.id,
        not missing,
        f"missing={missing} got={sorted(got)} model returned={raw}",
    )
    forbidden = FORBIDDEN + exp.get("forbidden", [])
    bad = sorted({k for k in got for f in forbidden if _key(f) in k})
    record("no soft skills/degrees", posting.id, not bad, f"forbidden={bad}")

    wm_ok = verified.work_mode in exp["work_mode"]
    record(
        "work mode",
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
        "pay text",
        posting.id,
        sal_ok,
        f"got={verified.salary_text!r} period={verified.salary_period.value}",
    )

    assert not missing, f"missing skills {missing}; got {sorted(got)}"
    assert not bad, f"counted non-skills {bad}"
    assert wm_ok, f"work mode {verified.work_mode}"
    assert sal_ok, f"pay text {verified.salary_text!r} / {verified.salary_period}"
