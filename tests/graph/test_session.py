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
    assert "Which kind of engineer?" in (out / "questions.md").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in (out / "postings.jsonl").read_text().splitlines()]
    assert len(rows) == brief["run_notes"]["postings_relevant"]
    # every posting id cited in the brief is present in the evidence file
    evidence = {row["id"] for row in rows}
    for ins in brief["insights"]:
        assert set(ins["supporting_posting_ids"]) <= evidence
