"""Regression tests for problems seen in the live sample runs of 2026-12-13:

- "Engineer, Texas" was given seniority "mid" nobody asked for, which searched "mid software
  engineer" and dropped every Senior posting;
- the relevance model answered 10 of 60 titles and the other 50 were kept unchecked;
- the suggested title was "Senior Application Software Engineer, NetSuite SuiteBilling";
- a brief said "roughly a quarter" for a computed 32%.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

from talent_scout.analysis.dedupe import core_title
from talent_scout.analysis.grounding import allowed_from, ungrounded_numbers, verbal_shares
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes.intake import keep_stated_fields
from talent_scout.graph.nodes.plan import _base_plan
from talent_scout.graph.nodes.process import process_postings
from talent_scout.schemas.analysis import TitleRelevanceBatch
from talent_scout.schemas.common import Seniority, WorkMode
from talent_scout.schemas.plan import SearchPlan, SearchPlanDraft
from talent_scout.schemas.request import HiringRequest, ResolvedRequest
from tests.fakes import FakeJobs, ScriptedLLM, _human_text, make_postings


def resolved(**kw) -> ResolvedRequest:
    base = dict(
        role="Software Engineer",
        country_code="us",
        country_name="United States",
        where="Austin",
        location_label="Austin, Texas, United States",
        city="Austin",
        region="Texas",
        local_currency="USD",
        report_currency="USD",
        currency_source="market_default",
    )
    return ResolvedRequest(**{**base, **kw})


# ---- seniority and work mode only when the user said so --------------------------------------
def test_invented_seniority_is_cleared_and_noted():
    req = HiringRequest(role="Software Engineer", seniority=Seniority.MID, region="Texas")
    out, notes = keep_stated_fields(req, "Engineer, Texas Software engineer Austin")
    assert out.seniority is None
    assert notes and "mid" in notes[0]


def test_stated_seniority_and_work_mode_are_kept():
    req = HiringRequest(
        role="Java Developer", seniority=Seniority.SENIOR, work_mode=WorkMode.REMOTE
    )
    out, notes = keep_stated_fields(req, "Sr. Java developer, remote, Austin TX")
    assert out.seniority is Seniority.SENIOR and out.work_mode is WorkMode.REMOTE
    assert notes == []
    req = HiringRequest(role="Data Analyst", seniority=Seniority.JUNIOR)
    assert keep_stated_fields(req, "entry-level data analyst")[0].seniority is Seniority.JUNIOR


def test_invented_work_mode_is_cleared():
    req = HiringRequest(role="Data Analyst", work_mode=WorkMode.HYBRID)
    out, notes = keep_stated_fields(req, "Data Analyst, Bangalore")
    assert out.work_mode is None and notes


def test_level_words_are_removed_from_variants_when_no_level_was_asked():
    draft = SearchPlanDraft(
        title_variants=["mid software engineer", "software developer", "staff nurse"],
        exclude_terms=[],
        max_days_old=30,
        target_postings=150,
        rationale="x",
    )
    variants = _base_plan(resolved(), draft).title_variants
    assert "mid software engineer" not in variants
    assert "software engineer" in variants
    assert "staff nurse" in variants  # "staff" is part of a real title, not only a level


# ---- relevance: retry skipped titles; alternate variants are judged, not auto-accepted --------
def _process(postings, llm, variants=("software engineer", "application engineer")):
    state = {
        "plan": SearchPlan(
            title_variants=list(variants), country_code="us", where="Austin", title_only=True
        ),
        "resolved": resolved(),
        "postings": {p.id: p for p in postings},
    }
    runtime = SimpleNamespace(context=ScoutContext(llm=llm, jobs=FakeJobs({})))
    return process_postings(state, runtime)


def test_titles_the_model_skips_are_asked_again():
    titles = [f"Backend Platform Developer {chr(65 + i)}" for i in range(12)]
    postings = [
        p.model_copy(update={"title": t}) for p, t in zip(make_postings(12), titles, strict=True)
    ]
    calls = []

    def lazy_then_complete(messages):
        lines = re.findall(r"^(\d+)\. (.*)$", _human_text(messages), re.M)
        calls.append(len(lines))
        keep = lines[:2] if len(calls) == 1 else lines  # first answer stops after two titles
        return TitleRelevanceBatch(
            judgements=[
                {"index": int(i), "title": t, "relevant": False, "reason": "test"} for i, t in keep
            ]
        )

    out = _process(postings, ScriptedLLM({TitleRelevanceBatch: lazy_then_complete}))
    assert calls == [12, 10]
    assert len(out["excluded"]) == 12 and out["relevant_ids"] == []
    assert not any("no relevance judgement" in w for w in out["warnings"])


def test_alternate_variant_titles_go_to_the_judge():
    postings = make_postings(3, title="Software Engineer") + make_postings(
        3, prefix="a", title="Application Engineer"
    )
    seen: list[str] = []

    def judge(messages):
        lines = re.findall(r"^(\d+)\. (.*)$", _human_text(messages), re.M)
        seen.extend(t for _, t in lines)
        return TitleRelevanceBatch(
            judgements=[
                {"index": int(i), "title": t, "relevant": False, "reason": "sales role"}
                for i, t in lines
            ]
        )

    out = _process(postings, ScriptedLLM({TitleRelevanceBatch: judge}))
    assert all("Application" in t for t in seen)  # software engineer titles were auto-accepted
    assert sorted(out["relevant_ids"]) == ["p0", "p1", "p2"]


# ---- suggested title ---------------------------------------------------------------------------
def test_core_title_drops_levels_and_team_names():
    assert core_title("Senior Application Software Engineer, NetSuite SuiteBilling") == (
        "Application Software Engineer"
    )
    assert core_title("Software Engineer II") == "Software Engineer"
    assert core_title("Sr. Data Analyst - Payments") == "Data Analyst"
    assert core_title("Associate Data Analyst (Hybrid)") == "Data Analyst"
    assert core_title("Staff Nurse") == "Staff Nurse"  # staff is not stripped from titles


# ---- shares written in words --------------------------------------------------------------------
def test_share_words_must_match_a_computed_share():
    allowed = allowed_from([104, 33], [0.317], [])
    assert ungrounded_numbers("roughly a quarter were posted last week", allowed) == ["a quarter"]
    assert ungrounded_numbers("about a third were posted last week", allowed) == []
    assert ungrounded_numbers("one in four disclose pay", allowed) == ["one in four"]


def test_share_words_ignore_ordinary_phrases():
    for text in ("a half-day workshop", "a third party agency", "a quarter of the year"):
        assert verbal_shares(text) == []


# ---- a network outage is waited out once; a failed split reports one line -----------------------
def _batch(items_for):
    from talent_scout.schemas.analysis import BatchExtraction

    return BatchExtraction(items=items_for)


def test_batch_lost_to_an_outage_is_retried_after_a_pause():
    from talent_scout.graph.nodes.analysis import _extract
    from talent_scout.llm.router import StructuredOutputError

    postings = make_postings(4)
    calls = []

    def flaky(_messages):
        calls.append(1)
        if len(calls) == 1:
            return StructuredOutputError("groq: APIConnectionError", transient=True)
        return _batch([])

    from talent_scout.schemas.analysis import BatchExtraction

    items, _, failures = _extract(postings, ScriptedLLM({BatchExtraction: flaky}), pause_s=0)
    assert len(calls) == 2 and failures == []


def test_content_failure_split_into_halves_reports_one_line():
    from talent_scout.graph.nodes.analysis import _extract
    from talent_scout.llm.router import StructuredOutputError
    from talent_scout.schemas.analysis import BatchExtraction

    def bad(_messages):
        return StructuredOutputError("invalid output")

    _, _, failures = _extract(make_postings(8), ScriptedLLM({BatchExtraction: bad}), pause_s=0)
    assert len(failures) == 1 and failures[0].startswith("8 postings not analysed")


def test_router_marks_pure_network_failures_as_transient():
    from talent_scout.llm.router import _is_transport_error

    class APIConnectionError(Exception):
        pass

    assert _is_transport_error(APIConnectionError("Connection error."))
    assert _is_transport_error(TimeoutError())
    assert not _is_transport_error(ValueError("bad json"))


def test_repeated_confidence_label_is_removed_from_insight_text():
    from talent_scout.graph.nodes.brief import strip_confidence_label

    assert strip_confidence_label("High: 31% of postings were new.") == "31% of postings were new."
    assert strip_confidence_label("**Low** - salaries are few.") == "Salaries are few."
    assert (
        strip_confidence_label("SQL is requested in 10% of postings (7 of 67) (medium confidence).")
        == "SQL is requested in 10% of postings (7 of 67)."
    )
    assert (
        strip_confidence_label("Pay median is INR 15 (5 postings) (Low Confidence), based on few.")
        == "Pay median is INR 15 (5 postings), based on few."
    )
    assert (
        strip_confidence_label("Low pay is common: see below.") == "Low pay is common: see below."
    )
    # trailing tags after a dash or comma (seen in the .14 Bangalore sample)
    assert (
        strip_confidence_label("6% of postings (8 of 133) disclose pay – High confidence.")
        == "6% of postings (8 of 133) disclose pay."
    )
    assert (
        strip_confidence_label("SQL in 5% (6 of 132), medium confidence") == "SQL in 5% (6 of 132)"
    )
    # a bare label in brackets (seen in the sampled .14 Bangalore sample)
    assert strip_confidence_label("6% of postings (8 of 133) disclose pay (High).") == (
        "6% of postings (8 of 133) disclose pay."
    )
    # the words mid-sentence are text, not a tag
    mid = "Shares are low - high confidence needs more postings than 20 here."
    assert strip_confidence_label(mid) == mid


def _lazy_relevance(answer_count):
    """A relevance model that answers only `answer_count(call_no, n_titles)` titles per call."""
    calls = []

    def respond(messages):
        lines = re.findall(r"^(\d+)\. (.*)$", _human_text(messages), re.M)
        calls.append(len(lines))
        keep = lines[: answer_count(len(calls), len(lines))]
        return TitleRelevanceBatch(
            judgements=[
                {"index": int(i), "title": t, "relevant": False, "reason": "test"} for i, t in keep
            ]
        )

    return calls, respond


def _titled_postings(n):
    titles = [f"Backend Platform Developer {chr(65 + i)}" for i in range(n)]
    return [
        p.model_copy(update={"title": t}) for p, t in zip(make_postings(n), titles, strict=True)
    ]


def test_skipped_titles_are_re_asked_in_short_lists_over_two_rounds():
    # A live run answered 2 of 19 titles, and one re-ask was not enough.
    # Call 1: 2 of 19. Re-ask round 1: lists of 10 and 7; the 10-list gets no answers, the
    # 7-list is answered. Round 2: the remaining 10 are answered.
    calls, respond = _lazy_relevance(lambda no, n: {1: 2, 2: 0}.get(no, n))
    out = _process(_titled_postings(19), ScriptedLLM({TitleRelevanceBatch: respond}))
    assert calls == [19, 10, 7, 10]
    assert len(out["excluded"]) == 19 and out["relevant_ids"] == []
    assert not any("no relevance judgement" in w for w in out["warnings"])


def test_re_asking_stops_when_the_model_answers_nothing():
    calls, respond = _lazy_relevance(lambda no, n: 2 if no == 1 else 0)
    out = _process(_titled_postings(19), ScriptedLLM({TitleRelevanceBatch: respond}))
    assert calls == [19, 10, 7]  # one round without progress, then stop
    assert len(out["relevant_ids"]) == 17  # unjudged titles are kept, and the run says so
    assert any("17 titles got no relevance judgement" in w for w in out["warnings"])
