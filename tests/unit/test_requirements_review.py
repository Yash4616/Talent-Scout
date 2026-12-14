"""Requirements review, 2026-12-14 (docs/AUDIT_2026-12-13.md, last section).

- A work-mode share was tagged High although almost no posting states a work mode (Bangalore
  sample: "0% remote or hybrid", High, with 3 of 83 postings saying anything).
- Half of Adzuna's countries post in other languages: work-mode quotes ("Homeoffice",
  "teletrabajo") were all dropped as unverified, and internships ("Praktikum", "Werkstudent",
  "Prácticas") whose titles contain the role were accepted unchecked.
- If every jobs-API search fails, the run stops with the reason rather than writing a
  zero-postings brief; a partial failure is reported in the run notes.
- A country written as a name ("United Kingdom", "USA") was discarded by the schema.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from talent_scout.analysis.aggregate import demand_stats
from talent_scout.analysis.insights import work_mode_confidence
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes.analysis import verify
from talent_scout.graph.nodes.process import INTERNSHIP_WORDS, folded_tokens, process_postings
from talent_scout.graph.routing import route_enough_postings
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import Confidence, Seniority, WorkMode
from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.stats import WorkModeStats
from tests.fakes import NOW, FakeJobs, ScriptedLLM, make_postings
from tests.unit.test_estimate_and_columns import aged, attempt, grounded, insights_of, market
from tests.unit.test_sample_run_fixes import resolved


# ---- work mode: confidence rests on the postings that state one ---------------------------------
def _work_mode_insight(work: WorkModeStats, n: int):
    d = demand_stats(aged([3] * n), n, raw_count=n, reported_total=None, window_days=30, now=NOW)
    return insights_of(market(d, coverage=n, work=work))["work_mode"]


def test_work_mode_share_is_low_when_almost_no_posting_states_one():
    # the Bangalore sample: 0 remote, 0 hybrid, 3 on-site of 83 was tagged High
    ins = _work_mode_insight(WorkModeStats(onsite=3), 83)
    assert ins.confidence is Confidence.LOW
    assert "work mode stated in 3 of 83 postings" in ins.confidence_reason
    assert "lower bound" in ins.confidence_reason
    assert "80 of 83 do not state a work mode" in ins.default_text
    assert grounded(ins)  # the new figures are in the insight's own facts


def test_work_mode_share_is_at_most_medium_while_most_postings_are_silent():
    # the Texas sample: 13 remote, 10 hybrid, 12 on-site of 242 was tagged High
    conf, why = work_mode_confidence(23, 35, 242)
    assert conf is Confidence.MEDIUM and "35 of 242" in why
    # when most postings do state a mode, the interval decides as before
    assert work_mode_confidence(60, 80, 100)[0] is Confidence.HIGH


# ---- other languages --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode, quote",
    [
        (WorkMode.HYBRID, "2 Tage Homeoffice pro Woche"),
        (WorkMode.REMOTE, "100% teletrabajo"),
        (WorkMode.HYBRID, "Télétravail partiel possible"),
        (WorkMode.HYBRID, "modalidad híbrida"),
        (WorkMode.ONSITE, "trabajo presencial en Madrid"),
        (WorkMode.ONSITE, "Arbeit vor Ort in München"),
    ],
)
def test_work_mode_quotes_in_other_languages_are_accepted(mode, quote):
    posting = make_postings(1)[0].model_copy(update={"description": f"Wir bieten: {quote}."})
    item = PostingExtraction(posting_id=posting.id, work_mode=mode, work_mode_evidence=quote)
    checked, drops = verify(item, posting)
    assert checked.work_mode is mode and drops == 0


def test_a_work_mode_quote_must_still_say_the_mode():
    posting = make_postings(1)[0].model_copy(update={"description": "Standort: München."})
    item = PostingExtraction(
        posting_id=posting.id, work_mode=WorkMode.REMOTE, work_mode_evidence="Standort: München"
    )
    checked, drops = verify(item, posting)
    assert checked.work_mode is WorkMode.UNKNOWN and drops == 1


def test_accents_are_folded_before_matching_words():
    assert {"practica", "stazysta"} <= folded_tokens("Prácticas / Stażysta")
    assert "werkstudent" in folded_tokens("Werkstudent Softwareentwicklung (m/w/d)")


def _process(postings, role="Software Engineer", seniority=None, fetch_log=None, round_no=0):
    state = {
        "plan": SearchPlan(
            title_variants=[role.lower()], country_code="de", where="Berlin", title_only=True
        ),
        "resolved": resolved(role=role, seniority=seniority),
        "postings": {p.id: p for p in postings},
        "fetch_log": fetch_log or [],
        "broaden_count": round_no,
    }
    llm = ScriptedLLM({})  # no relevance call is needed: every title here is decided in code
    runtime = SimpleNamespace(context=ScoutContext(llm=llm, jobs=FakeJobs({})))
    return process_postings(state, runtime)


INTERN_TITLES = [
    "Praktikum Software Engineer (m/w/d)",
    "Werkstudent Software Engineer",
    "Software Engineer - Prácticas",
    "Stagiaire Software Engineer",
    "Software Engineer Stażysta",
]


def test_internships_in_other_languages_are_excluded_unless_requested():
    titles = [*INTERN_TITLES, "Software Engineer"]
    postings = [
        p.model_copy(update={"title": t})
        for p, t in zip(make_postings(len(titles)), titles, strict=True)
    ]
    out = _process(postings)
    assert out["relevant_ids"] == [postings[-1].id]
    assert all(out["excluded"][p.id] == "internship (not requested)" for p in postings[:-1])

    wanted = _process(postings, seniority=Seniority.INTERN)  # an internship was asked for
    assert not any(r == "internship (not requested)" for r in wanted["excluded"].values())


def test_stage_manager_is_not_mistaken_for_a_french_internship():
    assert not folded_tokens("Stage Manager") & INTERNSHIP_WORDS
    p = make_postings(1)[0].model_copy(update={"title": "Software Engineer, Stage 2 team"})
    assert _process([p])["relevant_ids"] == [p.id]


# ---- the jobs API failing -----------------------------------------------------------------------
AUTH = "auth: Adzuna rejected the credentials (401)"


def test_every_search_failing_stops_the_run_with_the_reason():
    out = _process([], fetch_log=[attempt("software engineer", returned=0, total=None, error=AUTH)])
    assert "jobs API failed on every search" in out["abort_reason"]
    assert "401" in out["abort_reason"] and "ADZUNA_APP_KEY" in out["abort_reason"]
    assert route_enough_postings({**out, "broaden_count": 0}) == "__end__"  # no broadening


def test_some_searches_failing_is_reported_and_the_run_goes_on():
    postings = [p.model_copy(update={"title": "Software Engineer"}) for p in make_postings(3)]
    log = [
        attempt("software engineer", returned=3),
        attempt("software developer", returned=0, total=None, error="timeout: timed out"),
    ]
    out = _process(postings, fetch_log=log)
    assert "abort_reason" not in out and len(out["relevant_ids"]) == 3
    assert any("1 of 2 searches in fetch round 0 failed" in w for w in out["warnings"])


def test_failures_from_an_earlier_round_do_not_stop_a_later_one():
    log = [attempt("software engineer", returned=0, total=None, error=AUTH, round_=0)]
    assert _process([], fetch_log=log).get("abort_reason")  # round 0 itself: stop
    later = [*log, attempt("software engineer", returned=0, total=0, round_=1)]
    out = _process([], fetch_log=later, round_no=1)
    assert "abort_reason" not in out  # round 1 searched fine and found nothing: a real zero


# ---- country names -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "written, code",
    [("United Kingdom", "gb"), ("UK", "gb"), ("USA", "us"), ("U.S.", "us"), ("germany", "de")],
)
def test_country_names_become_adzuna_codes(written, code):
    assert HiringRequest(role="Data Analyst", country=written).country == code


# ---- findings from a live run on the deployed app ----------------------------------------------
def test_every_graph_step_has_a_progress_label():
    from talent_scout.graph.builder import build_graph
    from talent_scout.session import NODE_LABELS

    steps = set(build_graph().get_graph().nodes) - {"__start__", "__end__"}
    assert steps <= set(NODE_LABELS), steps - set(NODE_LABELS)  # "clarify" showed raw


def test_session_reports_each_step_as_it_starts():
    from talent_scout.graph.builder import build_graph, memory_persistence
    from talent_scout.session import ScoutSession
    from tests.fakes import default_handlers
    from tests.graph.test_graph import BANGALORE, ctx

    started, ended = [], []
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(40)})
    session = ScoutSession(build_graph(*memory_persistence()), ctx(llm, jobs))
    result = session.start(
        "Data Analyst, Bangalore",
        on_event=lambda node, _: ended.append(node),
        on_start=started.append,
    )
    assert result.status == "done"
    assert started[:2] == ["load_prefs", "intake"]
    assert set(ended) <= set(started)  # every finished step was announced when it began


def test_whole_state_question_offers_its_main_cities():
    from talent_scout.graph.nodes.intake import heuristic_ambiguities

    texas = HiringRequest(role="Registered Nurse", region="Texas", country="us")
    [question] = [a for a in heuristic_ambiguities(texas) if a.field == "location"]
    assert question.options[0] == "Whole of Texas" and "Houston" in question.options
    assert question.default_assumption == "Whole of Texas"


def test_extraction_prompt_excludes_the_employers_own_designations():
    from talent_scout.prompts import PROMPT_VERSION
    from talent_scout.prompts.analysis import EXTRACT_SYSTEM

    assert "Magnet status" in EXTRACT_SYSTEM and "Great Place to Work" in EXTRACT_SYSTEM
    assert "credentials" in EXTRACT_SYSTEM
    # Live RN run: "our clinical ladder based on Benner's model" came back as a skill. The
    # employer's own programmes, frameworks and culture are excluded in general terms too.
    prose = " ".join(EXTRACT_SYSTEM.split())
    assert "its own programmes, frameworks, benefits or culture" in prose
    assert "Benner's model" in prose and "shared governance" in prose
    assert "only when the candidate is asked to know or use it" in prose
    assert PROMPT_VERSION == "2026-12-14.16"


def test_prompts_state_the_general_rules_the_evals_found_missing():
    """Live evals (2026-12-14.14) lost a library named in brackets after a language, a practice
    written as an acronym and a named accounting task, and accepted an intern title for "any"
    seniority. The fixes are general rules, so no eval string may appear in the prompts."""
    from talent_scout.prompts.analysis import EXTRACT_SYSTEM
    from talent_scout.prompts.search import RELEVANCE_SYSTEM

    extract = " ".join(EXTRACT_SYSTEM.split())
    assert "every item in brackets, slashes, lists" in extract
    assert "One quote may back several skills" in extract
    assert "named procedures of the trade" in extract and "practices (acronyms too)" in extract
    relevance = " ".join(RELEVANCE_SYSTEM.split())
    assert "trainee, apprentice, graduate-scheme and working-student" in relevance
    assert '"seniority: any" does not request them' in relevance
    for prompt in (extract, relevance):
        for eval_string in ("pandas", "CI/CD", "bank reconciliation", "Data Analyst Intern"):
            assert eval_string not in prompt


def test_heuristic_question_is_not_asked_again_once_answered():
    """With the clarity model down, "whole of Utah" left the city empty and the code rule asked
    the same question in round 2 (seen while testing the UI)."""
    from langgraph.types import Command

    from talent_scout.graph.builder import build_graph, memory_persistence
    from talent_scout.schemas.request import ClarityAssessment
    from tests.fakes import default_handlers
    from tests.graph.test_graph import ctx, start

    utah = HiringRequest(role="Data Analyst", location_text="Utah", region="Utah", country="us")
    llm = ScriptedLLM(default_handlers(utah), fail_schemas={ClarityAssessment})
    context = ctx(llm, FakeJobs({"data analyst": make_postings(40)}))
    graph = build_graph(*memory_persistence())
    config, snap = start(graph, "Data Analyst, Utah", context)
    [question] = snap.interrupts[0].value["questions"]
    assert question["options"] == ["Whole of Utah"]
    graph.invoke(Command(resume={question["id"]: "Whole of Utah"}), config, context=context)
    snap = graph.get_state(config)
    assert not snap.interrupts and "brief" in snap.values
    assert snap.values["clarify_rounds"] == 1


def test_unfiltered_request_notes_cover_each_work_mode_and_skip_blank_details():
    from talent_scout.graph.nodes.intake import unfiltered_request_notes
    from talent_scout.schemas.common import WorkMode

    base = HiringRequest(role="Accountant", city="Pune", country="in")
    assert unfiltered_request_notes(base) == []
    assert unfiltered_request_notes(base.model_copy(update={"work_mode": WorkMode.UNKNOWN})) == []
    onsite = unfiltered_request_notes(base.model_copy(update={"work_mode": WorkMode.ONSITE}))
    assert onsite[0].startswith("On-site work was requested") and "state on-site" in onsite[0]
    hybrid = unfiltered_request_notes(base.model_copy(update={"work_mode": WorkMode.HYBRID}))
    assert "how many state hybrid" in hybrid[0]
    details = base.model_copy(update={"extra_details": ["  ", "visa sponsorship", "Tally"]})
    [note] = unfiltered_request_notes(details)
    assert note.startswith('Also noted from the request: "visa sponsorship"; "Tally".')
