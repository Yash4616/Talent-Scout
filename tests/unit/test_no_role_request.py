"""Audit M11: a request that names no job role ("jobs in Texas", "", "Texas").

The role is detected by code, asked for without a clarity-model call, never assumed or invented,
and a run that still has no role after the clarify rounds ends without searching.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from talent_scout.config import Thresholds as T
from talent_scout.graph.builder import build_graph, memory_persistence
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes.intake import (
    NO_ROLE,
    NO_ROLE_ABORT,
    ROLE_OPTIONS,
    assess_clarity,
    check_role_answered,
    check_role_stated,
    fallback_parse,
    intake,
    resolve_request,
    role_absent,
)
from talent_scout.schemas.request import HiringRequest, QAPair
from talent_scout.session import ScoutSession
from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings

TEXAS_NO_ROLE = HiringRequest(role=NO_ROLE, location_text="Texas", region="Texas", country="us")
TEXAS_ANALYST = TEXAS_NO_ROLE.model_copy(update={"role": "Data Analyst"})
BANGALORE = HiringRequest(
    role="Data Analyst",
    location_text="Bangalore",
    city="Bangalore",
    region="Karnataka",
    country="in",
)


def runtime(llm) -> SimpleNamespace:
    return SimpleNamespace(context=SimpleNamespace(llm=llm))


def qa(answer: str, assumed: bool = False, qid: str = "r1_q1", field: str = "role") -> QAPair:
    return QAPair(
        round=1,
        question_id=qid,
        question="Which job role?" if field == "role" else "Which city?",
        answer=answer,
        field=field,
        assumed=assumed,
    )


def ctx(llm, jobs) -> ScoutContext:
    return ScoutContext(
        llm=llm,
        jobs=jobs,
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=False,
        run_time_limit_s=0,  # no time limit in tests
    )


def session_for(llm, jobs) -> ScoutSession:
    return ScoutSession(build_graph(*memory_persistence()), ctx(llm, jobs))


# ---- detection ---------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "req",
    [
        HiringRequest(role=NO_ROLE),
        HiringRequest(role="Jobs"),
        HiringRequest(role="Any role"),
        HiringRequest(role="Hiring"),
        HiringRequest(role="Remote"),
        HiringRequest(role="Texas", location_text="Texas", region="Texas", country="us"),
        HiringRequest(role="Bangalore", city="Bangalore", country="in"),
        HiringRequest(role="?"),
    ],
    ids=lambda r: r.role,
)
def test_placeholder_or_place_is_not_a_role(req):
    assert role_absent(req)


@pytest.mark.parametrize(
    "req",
    [
        BANGALORE,
        HiringRequest(role="Engineer", region="Texas", country="us"),
        HiringRequest(role="Executive", city="Mumbai", country="in"),
        HiringRequest(role="CA", city="Mumbai", country="in"),  # Chartered Accountant
        HiringRequest(role="Recruiter"),
        HiringRequest(role="Market Research Analyst"),
        HiringRequest(role="x"),
    ],
    ids=lambda r: r.role,
)
def test_real_roles_are_kept(req):
    assert not role_absent(req)


def test_a_role_the_request_never_names_is_dropped():
    invented = TEXAS_NO_ROLE.model_copy(update={"role": "Software Engineer"})
    out, notes = check_role_stated(invented, "jobs in Texas")
    assert out.role == NO_ROLE and "Software Engineer" in notes[0]
    assert out.region == "Texas" and out.country == "us"  # the location is kept
    kept, notes = check_role_stated(BANGALORE, "Data Analyst, Bangalore")
    assert kept.role == "Data Analyst" and notes == []


def test_answered_role_must_come_from_the_users_answers():
    def role_after(role: str, *answers: QAPair) -> str:
        return check_role_answered(TEXAS_NO_ROLE.model_copy(update={"role": role}), list(answers))[
            0
        ].role

    assert role_after("Data Analyst", qa("data analyst")) == "Data Analyst"
    assert role_after("Software Engineer", qa("SWE")) == "Software Engineer"  # abbreviation
    assert role_after("Registered Nurse", qa("RN")) == "Registered Nurse"  # initials
    assert role_after("Registered Nurse", qa("nursing")) == "Registered Nurse"  # shared stem
    assert role_after("Software Engineer", qa("anything really")) == NO_ROLE  # invented
    # an assumed default is never a role the user named
    assert role_after("Software Engineer", qa("", qid="r1_q1"), qa("Software Engineer", True)) == (
        NO_ROLE
    )


def test_a_location_answer_never_names_the_role():
    """'SF' answered to the city question is not 'Software Engineer' ('LA' not 'Lab
    Assistant'): only answers to a role question count, and an abbreviation only when it is
    the whole answer."""

    def role_after(req: HiringRequest, *answers: QAPair) -> str:
        return check_role_answered(req, list(answers))[0].role

    sf = HiringRequest(
        role="Software Engineer", city="San Francisco", region="California", country="us"
    )
    la = HiringRequest(role="Lab Assistant", city="Los Angeles", region="California", country="us")
    vague_role = qa("anything really", qid="r1_q1")
    assert role_after(sf, vague_role, qa("SF", qid="r1_q2", field="location")) == NO_ROLE
    assert role_after(la, vague_role, qa("LA", qid="r1_q2", field="location")) == NO_ROLE
    # the same answers to the role question itself still name it
    assert role_after(sf, qa("SWE"), qa("SF", qid="r1_q2", field="location")) == (
        "Software Engineer"
    )
    # an abbreviation is read only when it is the whole answer, not one word among others
    assert role_after(la, qa("LA analyst")) == NO_ROLE
    assert role_after(la, qa("LA")) == "Lab Assistant"


# ---- requests and answers in another script ----------------------------------------------------
MUMBAI_HI = HiringRequest(role="Data Analyst", location_text="मुंबई", city="Mumbai", country="in")


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [("डेटा एनालिस्ट, मुंबई", MUMBAI_HI), ("Инженер", HiringRequest(role="Инженер"))],
    ids=["devanagari", "cyrillic"],
)
def test_request_in_another_script_goes_to_the_model_and_keeps_its_role(raw, parsed):
    llm = ScriptedLLM({HiringRequest: lambda _m: parsed})
    out = intake({"raw_request": raw}, runtime(llm))
    assert llm.calls == ["HiringRequest"]  # not mistaken for an empty request
    assert out["request"].role == parsed.role
    assert out["assumptions"] == []  # the role is not dropped as one the user never wrote


def test_role_in_another_script_is_a_role_but_the_place_alone_is_not():
    assert not role_absent(HiringRequest(role="डेटा एनालिस्ट", city="Mumbai", country="in"))
    assert not role_absent(HiringRequest(role="Инженер"))
    assert role_absent(HiringRequest(role="मुंबई", location_text="मुंबई", country="in"))


def test_role_answer_in_another_script_names_the_role():
    def role_after(role: str, answer: str) -> str:
        req = TEXAS_NO_ROLE.model_copy(update={"role": role})
        return check_role_answered(req, [qa(answer)])[0].role

    assert role_after("Data Analyst", "डेटा एनालिस्ट") == "Data Analyst"
    assert role_after("Software Engineer", "Инженер-программист") == "Software Engineer"
    assert role_after("Инженер", "Инженер") == "Инженер"


def test_fallback_parse_reads_jobs_in_place_as_no_role():
    req = fallback_parse("jobs in Texas")
    assert req.role == NO_ROLE and req.region == "Texas" and req.country == "us"
    assert fallback_parse("Data Analyst, Bangalore").role == "Data Analyst"


# ---- node level: no wasted model calls ---------------------------------------------------------
@pytest.mark.parametrize("raw", ["", "   ", "?!", "jobs", "any jobs please"])
def test_empty_or_filler_request_makes_no_llm_call(raw):
    llm = ScriptedLLM({})  # any call would be recorded (and fail)
    out = intake({"raw_request": raw}, runtime(llm))
    assert llm.calls == []
    assert out["request"].role == NO_ROLE


def test_llm_outage_on_jobs_in_place_keeps_the_place_and_no_role():
    llm = ScriptedLLM(default_handlers(TEXAS_NO_ROLE), fail_schemas={HiringRequest})
    out = intake({"raw_request": "jobs in Texas"}, runtime(llm))
    assert out["request"].role == NO_ROLE and out["request"].region == "Texas"


def test_missing_role_is_asked_without_a_clarity_model_call():
    llm = ScriptedLLM(default_handlers(TEXAS_NO_ROLE))
    out = assess_clarity(
        {"request": TEXAS_NO_ROLE, "clarify_rounds": 0, "qa_log": []}, runtime(llm)
    )
    assert llm.calls == []
    role_q = out["pending_questions"][0]
    assert role_q.field == "role" and role_q.options == ROLE_OPTIONS
    assert role_q.default_assumption == ""  # a role is never assumed
    # the cheap "whole state or a city?" rule rides along in the same round
    assert [q.field for q in out["pending_questions"]] == ["role", "location"]


def test_no_role_after_last_round_asks_nothing_and_resolve_stops():
    llm = ScriptedLLM(default_handlers(TEXAS_NO_ROLE))
    state = {"request": TEXAS_NO_ROLE, "clarify_rounds": T.MAX_CLARIFY_ROUNDS, "qa_log": []}
    assert assess_clarity(state, runtime(llm)) == {"pending_questions": []}
    assert llm.calls == []
    out = resolve_request(state)
    assert out["abort_reason"] == NO_ROLE_ABORT and "resolved" not in out


def test_missing_location_still_consults_the_model_and_offers_countries():
    """'Data Analyst' (no place): the location is asked by code, with options; the clarity model
    still runs, since it can catch a vague role in the same round."""
    req = HiringRequest(role="Data Analyst")
    llm = ScriptedLLM(default_handlers(req))
    out = assess_clarity({"request": req, "clarify_rounds": 0, "qa_log": []}, runtime(llm))
    assert llm.calls == ["ClarityAssessment"]
    [loc] = out["pending_questions"]
    assert loc.field == "location" and "India" in loc.options and loc.default_assumption == ""


# ---- graph level -------------------------------------------------------------------------------
def test_jobs_in_texas_asks_for_the_role_then_researches_the_answer():
    llm = ScriptedLLM(
        default_handlers(TEXAS_NO_ROLE, after_answers=TEXAS_ANALYST, variants=["data analyst"])
    )
    jobs = FakeJobs({"data analyst": make_postings(60, area=("US", "Texas"))})
    session = session_for(llm, jobs)

    r = session.start("jobs in Texas")
    assert r.status == "needs_input" and r.interrupt["type"] == "clarify"
    assert llm.calls == ["HiringRequest"]  # intake only: no clarity-model call
    questions = r.interrupt["questions"]
    assert [q["field"] for q in questions] == ["role", "location"]
    assert questions[0]["options"] == ROLE_OPTIONS and questions[0]["default_assumption"] == ""
    assert jobs.calls == []

    r = session.resume({"r1_q1": "Data Analyst", "r1_q2": "Whole of Texas"})
    assert r.status == "done", r.values.get("abort_reason")
    assert r.values["resolved"].role == "Data Analyst"
    assert llm.calls[:3] == ["HiringRequest", "HiringRequest", "ClarityAssessment"]
    assert llm.calls.count("ClarityAssessment") == 1
    assert jobs.calls


def test_still_no_role_after_vague_answers_ends_without_searching():
    llm = ScriptedLLM(default_handlers(TEXAS_NO_ROLE))
    jobs = FakeJobs({"data analyst": make_postings(60, area=("US", "Texas"))})
    session = session_for(llm, jobs)

    r = session.start("jobs in Texas")
    r = session.resume("")  # vague: nothing to apply, no model call
    assert r.status == "needs_input" and r.interrupt["round"] == 2
    assert [q["field"] for q in r.interrupt["questions"]] == ["role"]
    assert "still need a job role" in r.interrupt["questions"][0]["question"]

    r = session.resume("idk")
    assert r.status == "aborted"
    assert r.values["abort_reason"] == NO_ROLE_ABORT
    assert r.values["clarify_rounds"] == T.MAX_CLARIFY_ROUNDS
    assert "plan" not in r.values and "brief" not in r.values
    assert jobs.calls == []  # nothing fetched for an invented role
    assert llm.calls == ["HiringRequest"]  # one intake call in the whole run


def test_a_role_the_model_invents_from_the_answers_is_not_used():
    invented = TEXAS_NO_ROLE.model_copy(update={"role": "Software Engineer"})
    llm = ScriptedLLM(default_handlers(TEXAS_NO_ROLE, after_answers=invented))
    jobs = FakeJobs({"software engineer": make_postings(60, title="Software Engineer")})
    session = session_for(llm, jobs)

    session.start("jobs in Texas")
    r = session.resume("anything really")  # not vague by regex, so the model is asked
    assert r.status == "needs_input" and r.interrupt["questions"][0]["field"] == "role"
    r = session.resume("whatever you think")
    assert r.status == "aborted" and r.values["abort_reason"] == NO_ROLE_ABORT
    assert jobs.calls == []
    assert "ClarityAssessment" not in llm.calls
    assert any("Ignored role 'Software Engineer'" in a for a in r.values["assumptions"])


@pytest.mark.parametrize("raw", ["", "   "])
def test_empty_request_makes_no_llm_call_and_ends_honestly(raw):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(60)})
    session = session_for(llm, jobs)

    r = session.start(raw)
    assert r.status == "needs_input"
    assert [q["field"] for q in r.interrupt["questions"]] == ["role", "location"]
    assert llm.calls == []
    session.resume("")
    r = session.resume("")
    assert r.status == "aborted" and r.values["abort_reason"] == NO_ROLE_ABORT
    assert llm.calls == [] and jobs.calls == []


def test_llm_down_role_answer_is_used_as_typed():
    """With no model to apply answers, a typed role answer is still used, so a request without
    a role can finish rather than be asked forever."""
    llm = ScriptedLLM(
        default_handlers(TEXAS_NO_ROLE, variants=["data analyst"]), fail_schemas={HiringRequest}
    )
    jobs = FakeJobs({"data analyst": make_postings(60, area=("US", "Texas"))})
    session = session_for(llm, jobs)

    r = session.start("jobs in Texas")
    assert [q["field"] for q in r.interrupt["questions"]] == ["role", "location"]
    r = session.resume({"r1_q1": "Data Analyst", "r1_q2": "Whole of Texas"})
    assert r.status == "done" and r.values["resolved"].role == "Data Analyst"


def test_clear_request_is_unchanged():
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(80)})
    r = session_for(llm, jobs).start("Data Analyst, Bangalore")
    assert r.status == "done" and r.values["qa_log"] == []
    assert r.values["resolved"].role == "Data Analyst"
    assert llm.calls[:2] == ["HiringRequest", "ClarityAssessment"]
    assert llm.calls.count("ClarityAssessment") == 1
    assert jobs.calls
