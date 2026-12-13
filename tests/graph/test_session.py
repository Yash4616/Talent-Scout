import contextlib
import json

from talent_scout.graph.builder import build_graph, memory_persistence
from talent_scout.graph.context import ScoutContext
from talent_scout.schemas.request import Ambiguity, ClarityAssessment, HiringRequest
from talent_scout.session import ScoutSession, write_run
from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings


def test_session_pause_resume_and_artifacts(tmp_path):
    vague = HiringRequest(role="Engineer", region="Texas", country="us", location_text="Texas")
    amb = ClarityAssessment(
        reasoning="v",
        ambiguities=[
            Ambiguity(
                field="role",
                issue="x",
                question="Which kind of engineer?",
                options=["Software"],
                default_assumption="Software",
            )
        ],
    )
    after = vague.model_copy(update={"role": "Software Engineer"})
    llm = ScriptedLLM(
        default_handlers(vague, clarity=[amb], after_answers=after, variants=["software engineer"])
    )
    jobs = FakeJobs(
        {"software engineer": make_postings(45, title="Software Engineer", area=("US", "Texas"))}
    )
    context = ScoutContext(
        llm=llm, jobs=jobs, now=lambda: NOW, fx_lookup=lambda a, b: None, review_plan=True
    )
    session = ScoutSession(build_graph(*memory_persistence()), context)
    events: list[str] = []

    r = session.start("Engineer, Texas", "u", lambda node, _: events.append(node))
    assert r.status == "needs_input" and r.interrupt["type"] == "clarify"
    r = session.resume({"r1_q1": "Software"}, lambda node, _: events.append(node))
    assert r.status == "needs_input" and r.interrupt["type"] == "review_plan"
    r = session.resume("approve")
    assert r.status == "done"
    assert "intake" in events and "clarify" in events

    out = write_run(r.values, tmp_path / "run")
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert brief["run_notes"]["questions_asked"][0]["answer"] == "Software"
    # time per stage is measured from the graph's task events (pauses excluded)
    stages = brief["run_notes"]["seconds_by_stage"]
    assert {"understand request", "fetch postings", "write brief"} <= set(stages)
    assert "Which kind of engineer?" in (out / "questions.md").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in (out / "postings.jsonl").read_text().splitlines()]
    assert len(rows) == brief["run_notes"]["postings_relevant"]
    # every posting id cited in the brief is present in the evidence file
    evidence = {row["id"] for row in rows}
    for ins in brief["insights"]:
        assert set(ins["supporting_posting_ids"]) <= evidence


def test_run_cut_off_mid_step_is_incomplete_and_can_be_continued():
    """A crash (or a Streamlit refresh) mid-run leaves steps scheduled in the checkpoint; the
    session reports "incomplete" and continues from there instead of "aborted"."""
    from talent_scout.schemas.brief import BriefNarrative

    req = HiringRequest(
        role="Data Analyst",
        city="Bangalore",
        region="Karnataka",
        country="in",
        location_text="Bangalore",
    )
    handlers = default_handlers(req)
    original = handlers[BriefNarrative]
    calls = {"n": 0}

    def crash_once(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt  # stands in for the process dying mid-step
        return original(messages)

    handlers[BriefNarrative] = crash_once
    context = ScoutContext(
        llm=ScriptedLLM(handlers),
        jobs=FakeJobs({"data analyst": make_postings(60)}),
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=False,
    )
    session = ScoutSession(build_graph(*memory_persistence()), context)
    with contextlib.suppress(KeyboardInterrupt):
        session.start("Data Analyst, Bangalore", "u")
    assert session.current().status == "incomplete"
    done = session.continue_run()
    assert done.status == "done" and done.values["brief"].summary


def test_zero_postings_never_shows_a_confident_outlook():
    req = HiringRequest(
        role="Underwater Welder",
        city="Shimla",
        region="Himachal Pradesh",
        country="in",
        location_text="Shimla",
    )
    context = ScoutContext(
        llm=ScriptedLLM(default_handlers(req)),
        jobs=FakeJobs({}),
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=False,
    )
    r = ScoutSession(build_graph(*memory_persistence()), context).start("x", "u")
    outlook = r.values["brief"].hiring_outlook
    assert outlook.sufficient_data is False and outlook.confidence.value == "Low"
    assert "not enough data to judge" in r.values["brief_markdown"]
    assert not any("-1" in s for s in outlook.signals)  # broadening no longer argues "easy"
