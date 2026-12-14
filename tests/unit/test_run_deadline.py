"""Time across pauses and the run-level time limit (audit L4 and H1).

- Time by stage covers the whole run: a run paused for a human is resumed by a new session
  (each Streamlit rerun, or a new process), which starts from the totals the earlier segments
  saved, and nothing is counted twice.
- The time limit is measured on active time (pauses excluded). Past it, batches not yet sent
  to the LLM are skipped and counted in the run notes, the brief text comes from the
  deterministic template, and the router does not wait for token budget past the limit.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from talent_scout.analysis.aggregate import demand_stats
from talent_scout.analysis.insights import build_insights as build_insight_list
from talent_scout.analysis.outlook import assess_outlook
from talent_scout.config import Thresholds as T
from talent_scout.graph.builder import build_graph, memory_persistence
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.nodes.analysis import (
    TIME_LIMIT_SKIP,
    _extract,
    analyse_batch,
    canonicalize_skills,
    time_limit_summary,
)
from talent_scout.graph.nodes.brief import template_brief, validate_brief, write_brief
from talent_scout.graph.routing import route_after_validation
from talent_scout.graph.state import BatchTask
from talent_scout.infra.cache import NullCache, SqliteKV
from talent_scout.infra.ratelimit import TokenWindowLimiter
from talent_scout.infra.timing import RunTimer
from talent_scout.llm.router import (
    PAST_TIME_LIMIT,
    LLMRouter,
    Provider,
    StructuredOutputError,
    _capped_wait,
    run_time_budget,
)
from talent_scout.schemas.analysis import BatchExtraction, PostingExtraction, SkillMention
from talent_scout.schemas.common import Confidence
from talent_scout.schemas.plan import SearchPlanDraft
from talent_scout.schemas.request import HiringRequest
from talent_scout.schemas.stats import MarketStats, SalaryStats, WorkModeStats
from talent_scout.session import TIMING_NS, ScoutSession
from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings

BANGALORE = HiringRequest(
    role="Data Analyst",
    location_text="Bangalore",
    city="Bangalore",
    region="Karnataka",
    country="in",
)


class ScriptedGraph:
    """Stands in for the compiled graph: each drive replays (node, seconds) steps as the start
    and finish task events LangGraph's "tasks" stream sends, moving a fake clock between them."""

    def __init__(self, clock: list[float], drives: list[list[tuple[str, float]]]):
        self.clock, self.drives, self.n = clock, list(drives), 0

    def stream(self, payload, config, context=None, stream_mode=None):
        for node, seconds in self.drives.pop(0):
            self.n += 1
            task_id = f"task-{self.n}"
            yield "tasks", {"id": task_id, "name": node, "input": {}}
            self.clock[0] += seconds
            yield "tasks", {"id": task_id, "name": node, "result": {}}
            yield "updates", {node: {}}

    def get_state(self, config):
        return SimpleNamespace(values={}, interrupts=(), next=())


def _context(now: list[float], cache, limit: float | None = 300.0) -> ScoutContext:
    return ScoutContext(
        llm=ScriptedLLM({}),
        jobs=FakeJobs({}),
        cache=cache,
        timer=RunTimer(clock=lambda: now[0]),
        run_time_limit_s=limit,
    )


# ---- time by stage across pauses (L4) ------------------------------------------------------------
def test_time_by_stage_carries_across_sessions_on_one_thread(tmp_path):
    kv = SqliteKV(tmp_path / "kv.sqlite")
    now = [0.0]
    graph = ScriptedGraph(
        now,
        [
            [("intake", 2.0), ("clarify", 1.0)],  # runs until the clarifying question
            [("incorporate_answers", 1.0), ("plan_search", 4.0)],  # after the answer
        ],
    )
    first = ScoutSession(graph, _context(now, kv), thread_id="t1")
    first.start("Engineer, Texas", "u")
    assert first.context.timer.by_stage() == {"understand request": 3.0}

    now[0] += 900  # the user takes 15 minutes to answer; the rerun builds a new session
    second = ScoutSession(graph, _context(now, kv), thread_id="t1")
    assert second.context.timer.by_stage() == {"understand request": 3.0}  # before it drives
    second.resume({"r1_q1": "Software"})
    timer = second.context.timer
    assert timer.by_stage() == {"understand request": 4.0, "plan search": 4.0}
    assert timer.total() == 8.0
    assert timer.active() == 8.0  # the 900 s at the question is not run time

    # a later session (e.g. after a process restart) sees the same totals; other threads don't
    third = ScoutSession(graph, _context(now, kv), thread_id="t1")
    assert third.context.timer.by_stage() == {"understand request": 4.0, "plan search": 4.0}
    assert ScoutSession(graph, _context(now, kv), thread_id="t2").context.timer.by_stage() == {}


def test_a_new_run_on_a_reused_thread_id_starts_its_timing_from_zero(tmp_path):
    """Totals saved under a thread id whose checkpoint is gone (e.g. the checkpoint database
    was deleted) belong to an older run: a new run on that id starts from zero."""
    kv = SqliteKV(tmp_path / "kv.sqlite")
    kv.set(TIMING_NS, "t1", {"stages": {"plan search": 50.0}, "total": 50.0, "active": 290.0})
    now = [0.0]
    graph = ScriptedGraph(now, [[("intake", 2.0)]])  # get_state has no values: no run yet
    ctx = _context(now, kv, limit=300)
    session = ScoutSession(graph, ctx, thread_id="t1")
    session.start("x", "u")
    assert ctx.timer.by_stage() == {"understand request": 2.0}
    assert ctx.timer.active() == 2.0 and ctx.time_left() == 298.0
    saved = kv.get(TIMING_NS, "t1")
    assert saved["stages"] == {"understand request": 2.0} and saved["active"] == 2.0


def test_one_session_driving_twice_counts_each_segment_once(tmp_path):
    """The CLI starts and resumes on one session object: the totals saved after each drive
    already include the earlier drives, so they are overwritten, never added again."""
    kv = SqliteKV(tmp_path / "kv.sqlite")
    now = [0.0]
    graph = ScriptedGraph(now, [[("intake", 2.0)], [("plan_search", 3.0)], [("write_brief", 1.0)]])
    session = ScoutSession(graph, _context(now, kv), thread_id="t1")
    session.start("x", "u")
    now[0] += 100  # paused at the plan review
    session.resume("approve")

    expected = {"understand request": 2.0, "plan search": 3.0}
    assert session.context.timer.by_stage() == expected
    saved = kv.get(TIMING_NS, "t1")
    assert saved["stages"] == expected
    assert saved["total"] == 5.0 and saved["active"] == 5.0

    # a new session over the SAME context adopts the saved totals instead of adding them twice
    again = ScoutSession(graph, session.context, thread_id="t1")
    assert again.context.timer.by_stage() == expected
    again.resume("go")
    assert again.context.timer.by_stage() == {**expected, "write brief": 1.0}
    assert kv.get(TIMING_NS, "t1")["active"] == 6.0


# ---- active time and the limit ---------------------------------------------------------------
def test_active_time_counts_drives_only_not_pauses():
    now = [0.0]
    timer = RunTimer(clock=lambda: now[0])
    timer.begin()
    now[0] = 2.0
    assert timer.active() == 2.0  # the drive in progress counts
    timer.end()
    now[0] = 50.0  # waiting for a human
    assert timer.active() == 2.0
    timer.begin()
    now[0] = 53.0
    timer.end()
    assert timer.active() == 5.0


def test_time_limit_is_measured_on_active_time():
    now = [0.0]
    graph = ScriptedGraph(now, [[("intake", 4.0)], [("plan_search", 7.0)]])
    ctx = _context(now, NullCache(), limit=10)
    session = ScoutSession(graph, ctx, thread_id="t1")
    session.start("x", "u")
    now[0] += 3600  # an hour at the clarifying question does not use up the limit
    assert ctx.time_left() == 6.0 and not ctx.over_time_limit()
    session.resume("answer")
    assert ctx.time_left() == -1.0 and ctx.over_time_limit()
    # 0 or None means no limit
    for off in (0, None):
        assert _context(now, NullCache(), limit=off).time_left() is None


# ---- past the limit: analysis ------------------------------------------------------------------
def test_batch_not_started_before_the_limit_is_skipped_and_counted():
    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=10)
    ctx.timer.restore({"active": 12.0})  # 12 s of active time already used
    runtime = SimpleNamespace(context=ctx)

    out = analyse_batch(BatchTask(batch_id=3, postings=make_postings(8)), runtime)  # type: ignore[arg-type]
    assert llm.calls == []  # no LLM call was started, so none waits on a busy provider
    assert out == {
        "batch_failures": [
            "batch 3: 8 postings not analysed because the run's time limit was reached "
            "before their analysis started"
        ]
    }

    # the run notes total the skipped postings in one honest line
    state = {
        "analysis_ids": [p.id for p in make_postings(20)],
        "extractions": {},
        "batch_failures": out["batch_failures"] + ["batch 0: 2 postings missing from the output"],
    }
    res = canonicalize_skills(state, runtime)  # type: ignore[arg-type]
    assert res["warnings"] == [
        "8 of 20 postings selected for analysis were not analysed because the run's time "
        "limit (10 s of active time, pauses excluded) was reached. Skills, work mode and pay "
        "read from posting text cover only the postings that were analysed."
    ]


def test_model_fetch_turn_is_skipped_past_the_limit_and_the_round_ends():
    """The model's turn after the planned searches is skipped once the limit has passed; the
    round goes on with the postings the planned searches already found."""
    from langchain_core.messages import AIMessage, ToolMessage

    from talent_scout.graph.nodes.fetch import fetch_agent
    from talent_scout.graph.routing import PLANNED_TURN_ID, route_after_agent
    from talent_scout.schemas.plan import SearchPlan

    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=10)
    ctx.timer.restore({"active": 12.0})
    planned = AIMessage(
        "planned",
        id=f"{PLANNED_TURN_ID}-0",
        tool_calls=[{"name": "search_jobs", "id": "plan0x0", "args": {"what": "data analyst"}}],
    )
    state = {
        "plan": SearchPlan(title_variants=["data analyst"], country_code="in", where=None),
        "messages": [planned, ToolMessage("search 'data analyst': ...", tool_call_id="plan0x0")],
        "tool_calls_this_round": 1,
    }
    out = fetch_agent(state, SimpleNamespace(context=ctx))  # type: ignore[arg-type]
    assert "with_tools" not in llm.calls
    assert "decision on further searches was skipped" in out["warnings"][0]
    assert route_after_agent({**state, **out}) == "process_postings"


def test_failed_call_after_the_limit_is_not_retried_and_is_counted():
    calls = []

    def down(_messages):
        calls.append(1)
        return StructuredOutputError("groq: APIConnectionError", transient=True)

    items, _, failures = _extract(
        make_postings(8),
        ScriptedLLM({BatchExtraction: down}),
        pause_s=0,
        time_left=lambda: -1.0,
    )
    assert len(calls) == 1 and items == []  # no pause-and-retry, no split into halves
    assert len(failures) == 1
    assert failures[0].startswith(
        "8 postings not analysed because the run's time limit was reached"
    )


@pytest.mark.parametrize(
    ("message", "seconds_left"),
    [
        # the router failed fast rather than wait for token budget past the limit
        (f"groq/x: tokens-per-minute budget full; {PAST_TIME_LIMIT}", 30.0),
        # a content failure with under a second left: no time for the two halves
        ("groq/x: invalid JSON", 0.5),
    ],
    ids=["router-fail-fast", "under-a-second-left"],
)
def test_failure_at_the_limit_is_not_split_and_is_counted_as_skipped(message, seconds_left):
    calls = []

    def fail(_messages):
        calls.append(1)
        return StructuredOutputError(message)

    items, _, failures = _extract(
        make_postings(8),
        ScriptedLLM({BatchExtraction: fail}),
        pause_s=0,
        time_left=lambda: seconds_left,
    )
    assert len(calls) == 1 and items == []  # not split into halves
    assert len(failures) == 1
    assert failures[0].startswith(f"8 {TIME_LIMIT_SKIP}")

    # the run notes count all 8, not the generic "postings not analysed" wording
    state = {
        "analysis_ids": [p.id for p in make_postings(20)],
        "batch_failures": [f"batch 0: {failures[0]}"],
    }
    runtime = SimpleNamespace(context=SimpleNamespace(run_time_limit_s=60))
    [line] = time_limit_summary(state, runtime)  # type: ignore[arg-type]
    assert line.startswith("8 of 20 postings selected for analysis were not analysed")


def test_skill_merging_llm_is_skipped_after_the_limit():
    extraction = PostingExtraction(
        posting_id="p0",
        skills=[SkillMention(name="Quantum Basket Weaving", evidence="Quantum Basket Weaving")],
    )
    state = {"analysis_ids": ["p0"], "extractions": {"p0": extraction}, "batch_failures": []}

    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=10)
    ctx.timer.restore({"active": 12.0})
    res = canonicalize_skills(state, SimpleNamespace(context=ctx))  # type: ignore[arg-type]
    assert llm.calls == []  # the alias table only; unknown names are counted as written
    assert res["skill_map"] == {}
    assert len(res["warnings"]) == 1
    assert res["warnings"][0].startswith(
        "Skill-name merging LLM skipped for 1 names because the run's time limit was reached"
    )

    # within the limit the same state still gets the LLM merge
    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=300)
    canonicalize_skills(state, SimpleNamespace(context=ctx))  # type: ignore[arg-type]
    assert llm.calls == ["SkillCanonicalMap"]


# ---- past the limit: the brief -------------------------------------------------------------------
def test_write_brief_after_the_limit_goes_to_the_template_without_an_llm_call():
    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=300)
    ctx.timer.restore({"active": 301.0})
    out = write_brief({}, SimpleNamespace(context=ctx))  # type: ignore[arg-type]
    assert llm.calls == []
    assert out["narrative"] is None and out["brief_attempts"] == T.MAX_BRIEF_ATTEMPTS
    assert out["brief_errors"][0].startswith("run time limit was reached (300 s")
    state = dict(out)
    state.update(validate_brief(state))  # type: ignore[arg-type]
    assert route_after_validation(state) == "template_brief"  # type: ignore[arg-type]


def test_second_brief_attempt_after_the_limit_keeps_the_first_drafts_errors():
    llm = ScriptedLLM(default_handlers(BANGALORE))
    ctx = ScoutContext(llm=llm, jobs=FakeJobs({}), run_time_limit_s=300)
    ctx.timer.restore({"active": 301.0})
    first = ["summary must be 2-3 sentences; it has 1"]
    out = write_brief(
        {"brief_attempts": 1, "brief_errors": first},  # type: ignore[arg-type]
        SimpleNamespace(context=ctx),  # type: ignore[arg-type]
    )
    assert llm.calls == []
    errors = out["brief_errors"]
    assert errors[0] == (
        "run time limit was reached (300 s of active time) before the brief was rewritten"
    )
    assert errors[1:] == first  # the rejected draft's errors are not lost

    # the template's run note gives both reasons, the time limit first
    stats = MarketStats(
        demand=demand_stats(
            make_postings(40), 40, raw_count=40, reported_total=None, window_days=30, now=NOW
        ),
        salary=SalaryStats(
            currency="INR",
            analysed_postings=0,
            disclosed_postings=0,
            disclosure_share=None,
            predicted_excluded=0,
            unparseable=0,
            outliers_removed=0,
            converted_from_other_period=0,
        ),
        skills=[],
        work_mode=WorkModeStats(),
        top_titles=[],
        extraction_coverage=0,
    )
    state = {
        "stats": stats,
        "insights": build_insight_list(
            stats, "Data Analyst", "Bangalore", (Confidence.HIGH, "test"), []
        ),
        "outlook": assess_outlook(stats, None, 0, Confidence.HIGH),
        "resolved": SimpleNamespace(role="Data Analyst"),
        "brief_errors": errors,
    }
    [why] = template_brief(state)["warnings"]  # type: ignore[arg-type]
    assert why.startswith(
        "The brief text uses the deterministic template because the run time limit was reached"
    )
    assert "The earlier LLM draft failed validation: summary must be 2-3 sentences" in why


def test_run_past_the_limit_still_ends_with_a_template_brief_and_honest_notes():
    """The limit passes while planning; the batches are then skipped and the brief text comes
    from the template, with the run notes saying why and how many postings were skipped."""
    now = [0.0]
    handlers = default_handlers(BANGALORE)
    plan = handlers[SearchPlanDraft]

    def slow_plan(messages):
        now[0] += 400  # e.g. queued behind a rate-limited provider
        return plan(messages)

    handlers[SearchPlanDraft] = slow_plan
    llm = ScriptedLLM(handlers)
    context = ScoutContext(
        llm=llm,
        jobs=FakeJobs({"data analyst": make_postings(60)}),
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=False,
        timer=RunTimer(clock=lambda: now[0]),
        run_time_limit_s=300,
    )
    r = ScoutSession(build_graph(*memory_persistence()), context).start(
        "Data Analyst, Bangalore", "u"
    )
    assert r.status == "done"
    v = r.values
    notes = v["brief"].run_notes
    assert "BatchExtraction" not in llm.calls and "BriefNarrative" not in llm.calls
    assert notes.brief_generation == "template" and v["brief"].summary
    assert notes.postings_analysed == 0
    n = len(v["analysis_ids"])
    assert n > 0
    assert any(
        w.startswith(
            f"{n} of {n} postings selected for analysis were not analysed because the run's "
            "time limit (300 s of active time"
        )
        for w in notes.warnings
    )
    assert any(
        "deterministic template because the run time limit was reached" in w for w in notes.warnings
    )


# ---- the router never waits past the limit -------------------------------------------------------
def test_token_budget_wait_is_capped_by_the_run_time_left():
    assert _capped_wait(120.0) == (120.0, False)  # outside a run: unchanged
    with run_time_budget(lambda: 30.0):
        assert _capped_wait(120.0) == (30.0, True)
        assert _capped_wait(3.0) == (3.0, False)
    with run_time_budget(lambda: -5.0):
        assert _capped_wait(3.0) == (0.0, True)
    with run_time_budget(lambda: None):  # no limit set
        assert _capped_wait(120.0) == (120.0, False)
    assert _capped_wait(120.0) == (120.0, False)  # reset on leaving the block


class Out(BaseModel):
    answer: int


def test_router_fails_fast_instead_of_waiting_past_the_limit():
    sleeps: list[float] = []
    tpm = TokenWindowLimiter(1000, sleep=sleeps.append, clock=lambda: 0.0)
    tpm.acquire(1000)  # this minute's budget is used up

    def never(_messages):
        raise AssertionError("the model must not be called without budget")

    model = SimpleNamespace(with_structured_output=lambda *a, **k: SimpleNamespace(invoke=never))
    router = LLMRouter(roles={"reasoning": [Provider("fake/m", model, tpm=tpm)]})  # type: ignore[arg-type]
    with run_time_budget(lambda: 0.0), pytest.raises(StructuredOutputError) as err:
        router.structured(Out, [])
    assert sleeps == []  # no wait for the budget to free up
    assert err.value.transient is False  # not worth waiting and trying again
    assert "not waiting past the run time limit" in str(err.value)
