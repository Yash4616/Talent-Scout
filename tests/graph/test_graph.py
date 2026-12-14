"""End-to-end graph behaviour with a scripted LLM and fake jobs API (no network)."""

from __future__ import annotations

import uuid

import pytest
from langgraph.types import Command

from talent_scout.config import Thresholds as T
from talent_scout.graph.builder import build_graph, memory_persistence, sqlite_persistence
from talent_scout.graph.context import ScoutContext
from talent_scout.schemas.brief import BriefNarrative
from talent_scout.schemas.common import Outlook
from talent_scout.schemas.request import Ambiguity, ClarityAssessment, HiringRequest
from talent_scout.schemas.stats import FxNote
from talent_scout.tools.adzuna import SearchResult
from tests.fakes import NOW, FakeJobs, ScriptedLLM, default_handlers, make_postings

BANGALORE = HiringRequest(
    role="Data Analyst",
    location_text="Bangalore",
    city="Bangalore",
    region="Karnataka",
    country="in",
)


def ctx(llm, jobs, review_plan=False, **kw):
    return ScoutContext(
        llm=llm,
        jobs=jobs,
        now=lambda: NOW,
        fx_lookup=lambda a, b: None,
        review_plan=review_plan,
        **kw,
    )


def start(graph, raw, context, user="u1", thread=None):
    config = {"configurable": {"thread_id": thread or str(uuid.uuid4())}}
    graph.invoke({"raw_request": raw, "user_id": user}, config, context=context)
    return config, graph.get_state(config)


def resume(graph, config, value, context):
    graph.invoke(Command(resume=value), config, context=context)
    return graph.get_state(config)


@pytest.fixture
def graph():
    return build_graph(*memory_persistence())


def test_clear_request_runs_straight_through(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(80)})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    assert not snap.interrupts and "brief" in v
    assert v["qa_log"] == []  # no clarification pause
    assert v["enough_postings"] and v["broaden_count"] == 0
    brief = v["brief"]
    assert brief.run_notes.brief_generation == "llm"
    assert {i.id for i in brief.insights} >= {"demand_volume", "salary_range", "skill_1"}
    assert brief.recommendations.salary_band is not None
    assert brief.hiring_outlook.label in set(Outlook)
    assert "# Talent market brief" in v["brief_markdown"]
    # no pause: the run notes say so rather than leave the questions section out
    assert (
        "\n\n**Questions asked:** none (the request was clear)\n\n**Assumptions**"
        in (v["brief_markdown"])
    )
    # every analysed posting id in the brief exists in the fetched data
    for ins in brief.insights:
        assert set(ins.supporting_posting_ids) <= set(v["postings"])


def test_ambiguous_request_pauses_and_resumes_on_same_thread(graph):
    vague = HiringRequest(role="Engineer", location_text="Texas", region="Texas", country="us")
    resolved = HiringRequest(
        role="Software Engineer", location_text="Texas", city="Austin", region="Texas", country="us"
    )
    amb = ClarityAssessment(
        reasoning="vague",
        ambiguities=[
            Ambiguity(
                field="role",
                issue="many kinds",
                question="Which kind of engineer?",
                options=["Software", "Civil"],
                default_assumption="Software",
            ),
            Ambiguity(
                field="location",
                issue="state vs city",
                question="Whole state or a city?",
                options=["Whole state", "Austin"],
                default_assumption="Whole state",
            ),
        ],
    )
    llm = ScriptedLLM(
        default_handlers(
            vague, clarity=[amb], after_answers=resolved, variants=["software engineer"]
        )
    )
    jobs = FakeJobs(
        {
            "software engineer": make_postings(
                60, title="Software Engineer", area=("US", "Texas", "Austin")
            )
        }
    )
    context = ctx(llm, jobs)
    config, snap = start(graph, "Engineer, Texas", context)

    assert len(snap.interrupts) == 1
    payload = snap.interrupts[0].value
    assert payload["type"] == "clarify" and len(payload["questions"]) == 2
    assert "brief" not in snap.values

    snap = resume(graph, config, {"r1_q1": "Software", "r1_q2": "Austin"}, context)
    v = snap.values
    assert not snap.interrupts and "brief" in v
    assert [q.answer for q in v["qa_log"]] == ["Software", "Austin"]
    assert v["resolved"].role == "Software Engineer" and v["resolved"].where == "Austin"
    assert len(v["brief"].run_notes.questions_asked) == 2
    md = v["brief_markdown"]
    assert "**Questions asked**\n\n- Q: Which kind of engineer? A: Software" in md
    assert "none (the request was clear)" not in md


def test_vague_answers_get_one_follow_up_then_assumption(graph):
    vague = HiringRequest(role="Engineer", location_text="Texas", region="Texas", country="us")
    amb = ClarityAssessment(
        reasoning="vague",
        ambiguities=[
            Ambiguity(
                field="role",
                issue="many kinds",
                question="Which kind of engineer?",
                options=["Software", "Civil"],
                default_assumption="Software Engineer",
            )
        ],
    )
    after = vague.model_copy(update={"role": "Software Engineer"})
    llm = ScriptedLLM(
        default_handlers(
            vague, clarity=[amb, amb, amb], after_answers=after, variants=["software engineer"]
        )
    )
    jobs = FakeJobs(
        {"software engineer": make_postings(40, title="Software Engineer", area=("US", "Texas"))}
    )
    context = ctx(llm, jobs)
    config, snap = start(graph, "Engineer, Texas", context)
    snap = resume(graph, config, "not sure", context)
    assert snap.interrupts and snap.interrupts[0].value["round"] == 2  # follow-up asked
    snap = resume(graph, config, "", context)
    v = snap.values
    assert not snap.interrupts and "brief" in v
    assert v["clarify_rounds"] == T.MAX_CLARIFY_ROUNDS
    assert any(q.assumed for q in v["qa_log"])
    assert any("assumed" in a for a in v["assumptions"])


def test_too_few_postings_broadens_twice_then_continues(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(8)})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    assert v["broaden_count"] == T.MAX_BROADENS and not v["enough_postings"]
    assert "brief" in v and v["brief"].run_notes.broaden_rounds == 2
    assert any("directional" in w for w in v["brief"].run_notes.warnings)
    demand = next(i for i in v["brief"].insights if i.id == "demand_volume")
    assert demand.confidence.value == "Low"
    # the second broaden widened the location from the city to the region
    assert any(c["where"] == "Karnataka" for c in jobs.calls)


def test_delhi_searches_the_whole_ncr_metro(graph):
    """Most Delhi-area jobs are in Gurgaon (Haryana) and Noida (Uttar Pradesh): the search must
    use the metro radius and the location check must accept all three states."""
    delhi = HiringRequest(role="Data Analyst", location_text="Delhi", city="Delhi", country="in")
    ncr = (
        make_postings(20, prefix="g", area=("India", "Haryana", "Gurgaon"))
        + make_postings(15, prefix="n", area=("India", "Uttar Pradesh", "Noida"))
        + make_postings(5, prefix="d", area=("India", "Delhi", "New Delhi"))
        + make_postings(3, prefix="x", area=("India", "Karnataka", "Bangalore"))
    )
    llm = ScriptedLLM(default_handlers(delhi))
    jobs = FakeJobs({"data analyst": ncr})
    _, snap = start(graph, "Data Analyst, Delhi", ctx(llm, jobs))
    v = snap.values
    assert v["resolved"].metro == "Delhi NCR"
    assert jobs.calls[0]["where"] == "Delhi" and jobs.calls[0]["distance_km"] == 50
    assert len(v["relevant_ids"]) == 40 and v["enough_postings"]
    assert all(v["excluded"][p.id].startswith("outside") for p in ncr if p.id.startswith("x"))
    assert any("Delhi NCR" in a for a in v["brief"].run_notes.assumptions)


def test_zero_postings_gives_honest_no_data_brief(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    brief = snap.values["brief"]
    assert brief.run_notes.postings_relevant == 0
    assert brief.recommendations.salary_band is None
    assert [i.id for i in brief.insights] == ["demand_volume"]


def test_large_sample_is_batched_in_parallel_and_survives_a_failed_batch(graph):
    handlers = default_handlers(BANGALORE)
    original = handlers[
        __import__("talent_scout.schemas.analysis", fromlist=["BatchExtraction"]).BatchExtraction
    ]
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] == 2:
            from talent_scout.llm.router import StructuredOutputError

            return StructuredOutputError("simulated malformed output")
        return original(messages)

    from talent_scout.schemas.analysis import BatchExtraction

    handlers[BatchExtraction] = flaky
    llm = ScriptedLLM(handlers)
    jobs = FakeJobs({"data analyst": make_postings(250)})
    # sampling off: every one of the 200 relevant postings is read, in parallel batches
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs, analysis_sample_size=0))
    v = snap.values
    assert len(v["batches"]) >= 2
    assert len(v["analysis_ids"]) == 200  # tool fetches at most 200 per phrase
    assert "brief" in v
    # the failed batch was split and retried; anything still missing is reported, not hidden
    assert v["stats"].extraction_coverage <= len(v["analysis_ids"])


def test_more_than_200_relevant_postings_are_all_batched_and_merged(graph):
    """One phrase fetches at most 200 postings, so two variants are needed to pass 200. With
    sampling off every relevant posting is read, in many parallel batches, and every
    extraction is merged back (fan-in through the `extractions` reducer)."""
    handlers = default_handlers(BANGALORE, variants=["data analyst", "reporting analyst"])
    llm = ScriptedLLM(handlers)
    jobs = FakeJobs(
        {
            "data analyst": make_postings(150, prefix="d"),
            "reporting analyst": make_postings(150, prefix="r", title="Reporting Analyst"),
        }
    )
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs, analysis_sample_size=0))
    v = snap.values
    relevant = v["relevant_ids"]
    # the planned second variant asks for 100 (fetch.plan_searches): 150 + 100 postings
    assert len(relevant) == 250
    assert sorted(v["analysis_ids"]) == sorted(relevant)
    batched = [pid for batch in v["batches"] for pid in batch]
    assert sorted(batched) == sorted(relevant)  # every posting in exactly one batch
    assert len(v["batches"]) >= 10
    assert llm.calls.count("BatchExtraction") == len(v["batches"])
    assert not v.get("batch_failures")
    assert set(v["extractions"]) == set(relevant)
    assert v["stats"].extraction_coverage == 250
    assert v["brief"].run_notes.postings_analysed == 250
    assert not any("random sample" in a for a in v["brief"].run_notes.assumptions)


def test_large_market_reads_a_sample_in_depth_and_counts_every_posting(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(250)})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs, analysis_sample_size=50))
    v = snap.values
    relevant = v["relevant_ids"]
    assert len(relevant) == 200
    assert len(v["analysis_ids"]) == 50 and set(v["analysis_ids"]) <= set(relevant)
    stats = v["stats"]
    assert stats.demand.relevant_postings == 200  # counts use every relevant posting
    assert stats.salary.analysed_postings == 200  # structured pay too
    assert stats.extraction_coverage <= 50  # skills and work mode come from the sample
    assert any("random sample of 50 of the 200" in a for a in v["brief"].run_notes.assumptions)


def test_ungrounded_brief_is_retried_then_accepted(graph):
    handlers = default_handlers(BANGALORE)
    good = handlers[BriefNarrative]
    state = {"n": 0}

    def first_bad(messages):
        state["n"] += 1
        n = good(messages)
        if state["n"] == 1:
            return n.model_copy(update={"summary": "There are 9999 jobs. Pay is high."})
        return n

    handlers[BriefNarrative] = first_bad
    llm = ScriptedLLM(handlers)
    _, snap = start(
        graph, "Data Analyst, Bangalore", ctx(llm, FakeJobs({"data analyst": make_postings(80)}))
    )
    v = snap.values
    assert v["brief"].run_notes.brief_generation == "llm_after_retry"
    assert "9999" not in v["brief"].summary


def test_llm_outage_falls_back_to_template_brief(graph):
    handlers = default_handlers(BANGALORE)
    llm = ScriptedLLM(handlers, fail_schemas={BriefNarrative})
    _, snap = start(
        graph, "Data Analyst, Bangalore", ctx(llm, FakeJobs({"data analyst": make_postings(80)}))
    )
    brief = snap.values["brief"]
    assert brief.run_notes.brief_generation == "template"
    assert brief.insights and brief.summary


def test_model_that_never_calls_tools_still_fetches(graph):
    """The approved plan is searched by code at the start of each round, so a model that
    makes no tool call (or is down) cannot leave the brief without data."""
    from langchain_core.messages import AIMessage

    llm = ScriptedLLM(default_handlers(BANGALORE), tool_script=lambda m: AIMessage("no"))
    jobs = FakeJobs({"data analyst": make_postings(50)})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    assert v["fetch_log"][0].source == "plan" and "brief" in v


def test_model_decides_after_planned_searches_even_when_the_target_is_met(graph):
    """The planned searches alone meet the target, yet the model still gets its turn. Here it
    chooses a new phrase; that search is logged as the agent's and its postings are merged."""
    from langchain_core.messages import AIMessage, ToolMessage

    seen: list[list] = []

    def search_new_phrase_once(messages):
        seen.append(messages)
        searched = [m.content for m in messages if isinstance(m, ToolMessage)]
        if any("'bi analyst'" in c for c in searched):
            return AIMessage("Searched the plan and 'bi analyst'; stopping.")
        call = {"name": "search_jobs", "id": "call0", "args": {"what": "bi analyst"}}
        return AIMessage(content="", tool_calls=[call])

    llm = ScriptedLLM(default_handlers(BANGALORE), tool_script=search_new_phrase_once)
    jobs = FakeJobs(
        {
            "data analyst": make_postings(150),
            "bi analyst": make_postings(20, prefix="bi", title="BI Analyst"),
        }
    )
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    planned, *rest = v["fetch_log"]
    assert planned.source == "plan" and planned.returned >= v["plan"].target_postings
    # the model got its turn although the plan had already met the target ...
    first_turn = seen[0]
    assert sum(isinstance(m, ToolMessage) for m in first_turn) == 1  # it saw the planned result
    assert "Total unique so far: 150 (target 100)" in first_turn[-1].content
    # ... and its own search is recorded and merged
    agent = [a for a in rest if a.source == "agent"]
    assert [a.what for a in agent] == ["bi analyst"] and agent[0].returned == 20
    assert {f"bi{i}" for i in range(20)} <= set(v["postings"])
    assert {f"bi{i}" for i in range(20)} <= set(v["relevant_ids"])
    # one model turn: after its own search the target is still met, so the round ends there
    assert llm.calls.count("with_tools") == 1
    assert "brief" in v


def test_model_down_after_planned_searches_keeps_their_results(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE), tool_script=None)  # tool calling unavailable
    jobs = FakeJobs({"data analyst": make_postings(20)})  # below target: the model gets a turn
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    assert "brief" in v
    assert {a.source for a in v["fetch_log"]} == {"plan"}  # no duplicate direct re-search
    assert any("after the planned searches" in w for w in v["warnings"])


def test_plan_review_edit_validation_and_approval(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(80), "bi analyst": make_postings(5, "b")})
    context = ctx(llm, jobs, review_plan=True)
    config, snap = start(graph, "Data Analyst, Bangalore", context)
    assert snap.interrupts[0].value["type"] == "review_plan"

    snap = resume(graph, config, {"action": "edit", "changes": {"max_days_old": 999}}, context)
    assert snap.interrupts[0].value["type"] == "review_plan"
    assert "rejected" in snap.interrupts[0].value["error"]

    snap = resume(
        graph,
        config,
        {
            "action": "edit",
            "changes": {"title_variants": ["data analyst", "bi analyst"], "max_days_old": 14},
        },
        context,
    )
    v = snap.values
    assert "brief" in v and v["plan"].max_days_old == 14
    assert v["brief"].run_notes.plan_review.startswith("edited by user")


def test_plan_review_cancel_ends_run(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    context = ctx(llm, FakeJobs({}), review_plan=True)
    config, _ = start(graph, "Data Analyst, Bangalore", context)
    snap = resume(graph, config, "cancel", context)
    assert snap.values.get("cancelled") and "brief" not in snap.values and not snap.next


def test_unsupported_country_aborts_without_fabricating(graph):
    req = HiringRequest(role="Data Analyst", city="Lagos", country="ng")
    llm = ScriptedLLM(default_handlers(req))
    context = ctx(llm, FakeJobs({}))
    config, snap = start(graph, "Data Analyst, Lagos", context)
    assert snap.interrupts  # asked to pick a supported country
    snap = resume(graph, config, "", context)
    snap = resume(graph, config, "", context)
    assert snap.values.get("abort_reason") and "brief" not in snap.values


def test_long_term_memory_remembers_currency_across_threads(graph):
    with_ccy = BANGALORE.model_copy(update={"currency": "USD"})
    jobs = FakeJobs({"data analyst": make_postings(60)})

    def rate(a, b):
        return FxNote(
            from_currency=a, to_currency=b, rate=0.012, rate_date="2026-12-11", source="test"
        )

    c1 = ScoutContext(
        llm=ScriptedLLM(default_handlers(with_ccy)),
        jobs=jobs,
        now=lambda: NOW,
        fx_lookup=rate,
        review_plan=False,
    )
    start(graph, "Data Analyst, Bangalore, pay in USD", c1, user="alice")

    c2 = ScoutContext(
        llm=ScriptedLLM(default_handlers(BANGALORE)),
        jobs=jobs,
        now=lambda: NOW,
        fx_lookup=rate,
        review_plan=False,
    )
    _, snap = start(graph, "Data Analyst, Bangalore", c2, user="alice")  # new thread
    v = snap.values
    assert v["resolved"].currency_source == "saved_preference"
    assert v["brief"].recommendations.salary_band.currency == "USD"
    # a different user is unaffected
    _, other = start(graph, "Data Analyst, Bangalore", c2, user="bob")
    assert other.values["resolved"].currency_source == "market_default"


def test_paused_run_resumes_after_restart_with_sqlite(tmp_path):
    saver, store = sqlite_persistence(str(tmp_path / "cp.sqlite"), str(tmp_path / "st.sqlite"))
    vague = HiringRequest(role="Engineer", region="Texas", country="us", location_text="Texas")
    amb = ClarityAssessment(
        reasoning="v",
        ambiguities=[
            Ambiguity(
                field="role",
                issue="x",
                question="Which kind?",
                options=["Software"],
                default_assumption="Software",
            )
        ],
    )
    after = vague.model_copy(update={"role": "Software Engineer"})
    handlers = default_handlers(
        vague, clarity=[amb], after_answers=after, variants=["software engineer"]
    )
    jobs = FakeJobs(
        {"software engineer": make_postings(50, title="Software Engineer", area=("US", "Texas"))}
    )
    context = ctx(ScriptedLLM(handlers), jobs)
    config, snap = start(build_graph(saver, store), "Engineer, Texas", context)
    assert snap.interrupts

    # "restart": brand-new graph object and connections on the same database files
    saver2, store2 = sqlite_persistence(str(tmp_path / "cp.sqlite"), str(tmp_path / "st.sqlite"))
    graph2 = build_graph(saver2, store2)
    snap = resume(graph2, config, "Software", context)
    assert "brief" in snap.values and snap.values["resolved"].role == "Software Engineer"


def test_plan_edit_of_location_updates_filter_and_brief_location(graph):
    mumbai = make_postings(60, prefix="m", area=("India", "Maharashtra", "Mumbai"))
    llm = ScriptedLLM(default_handlers(BANGALORE))
    context = ctx(llm, FakeJobs({"data analyst": mumbai}), review_plan=True)
    config, _ = start(graph, "Data Analyst, Bangalore", context)
    snap = resume(graph, config, {"action": "edit", "changes": {"where": "Mumbai"}}, context)
    v = snap.values
    assert v["plan"].require_area_terms == []  # the Karnataka filter no longer applies
    assert v["brief"].location.startswith("Mumbai") and "Bangalore" not in v["brief"].location
    assert len(v["relevant_ids"]) == 60


def test_broadened_location_is_what_the_brief_reports(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FakeJobs({"data analyst": make_postings(8)})
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, jobs))
    v = snap.values
    assert v["plan"].where == "Karnataka"  # widened city -> state on the second broaden
    assert v["brief"].location == "Karnataka, India"
    demand = next(i for i in v["brief"].insights if i.id == "demand_volume")
    assert "Karnataka, India" in demand.text


def test_a_used_thread_cannot_start_a_second_run(graph):
    from talent_scout.session import ScoutSession

    llm = ScriptedLLM(default_handlers(BANGALORE))
    session = ScoutSession(graph, ctx(llm, FakeJobs({"data analyst": make_postings(40)})))
    assert session.start("Data Analyst, Bangalore").status == "done"
    with pytest.raises(ValueError, match="already holds a run"):
        session.start("Data Analyst, Bangalore")


# ---- failures and edge cases from the brief -----------------------------------------------------
class FailingJobs(FakeJobs):
    """Every search fails the way Adzuna does with rejected keys."""

    def search(self, **kw):
        self.calls.append(kw)
        return SearchResult(what=kw["what"], error="auth: Adzuna rejected the credentials (401)")


def test_jobs_api_failing_everywhere_stops_instead_of_writing_an_empty_brief(graph):
    from talent_scout.session import ScoutSession

    llm = ScriptedLLM(default_handlers(BANGALORE))
    jobs = FailingJobs({})
    result = ScoutSession(graph, ctx(llm, jobs)).start("Data Analyst, Bangalore")
    assert result.status == "aborted" and "brief" not in result.values
    assert "jobs API failed on every search" in result.values["abort_reason"]
    assert result.values["broaden_count"] == 0  # no broadening against a failing API
    assert len(jobs.calls) == 1  # the one planned search, not repeated twice more
    assert "BriefNarrative" not in llm.calls


def test_brief_markdown_sections_and_lead_skills_note(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    _, snap = start(
        graph, "Data Analyst, Bangalore", ctx(llm, FakeJobs({"data analyst": make_postings(80)}))
    )
    md = snap.values["brief_markdown"]
    lines = md.splitlines()
    # a bold heading straight after a list line is read as part of that bullet (CommonMark)
    for i, line in enumerate(lines):
        if line.startswith("**") and not line.startswith("**Hiring outlook"):
            assert lines[i - 1] == "", f"no blank line before {line!r}"
    rec = snap.values["brief"].recommendations
    assert rec.lead_skills and "lower bounds" in rec.lead_skills_note
    assert f"({rec.lead_skills[-1].share:.0%}). Shares of the 80 analysed postings" in md


def test_no_data_brief_says_why_no_skill_is_recommended(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    _, snap = start(graph, "Data Analyst, Bangalore", ctx(llm, FakeJobs({})))
    md = snap.values["brief_markdown"]
    assert "**Lead the job description with:** no skill recommended. No posting text" in md
    # the banner already says it; the template reason no longer repeats it word for word
    assert "Not enough data to judge; indicative only" not in md


# ---- model-decided fetch, large batches, request notes ------------------------------------------
def test_requested_work_mode_and_extra_details_are_noted_not_silently_dropped(graph):
    from talent_scout.schemas.common import WorkMode

    remote = BANGALORE.model_copy(
        update={"work_mode": WorkMode.REMOTE, "extra_details": ["fintech experience"]}
    )
    llm = ScriptedLLM(default_handlers(remote))
    jobs = FakeJobs({"data analyst": make_postings(60)})
    raw = "Data Analyst, Bangalore, remote, fintech experience"
    _, snap = start(graph, raw, ctx(llm, jobs))
    v = snap.values
    assert v["resolved"].work_mode is WorkMode.REMOTE
    notes = v["brief"].run_notes.assumptions
    mode = next(a for a in notes if a.startswith("Remote work was requested"))
    assert "cannot filter by work mode" in mode and "how many state remote" in mode
    extra = next(a for a in notes if "fintech experience" in a)
    assert "not used as a search filter" in extra
    # the search itself is unchanged: no work-mode words were added to the query
    assert [c["what"] for c in jobs.calls] == ["data analyst"]


def test_no_work_mode_or_details_requested_adds_no_note(graph):
    llm = ScriptedLLM(default_handlers(BANGALORE))
    _, snap = start(
        graph, "Data Analyst, Bangalore", ctx(llm, FakeJobs({"data analyst": make_postings(40)}))
    )
    notes = snap.values["brief"].run_notes.assumptions
    assert not any("work was requested" in a or "Also noted" in a for a in notes)
