"""Search precision and speed: title-only search, variant pruning, the review-word gate, the
parallel fetch round with its early stop, the structured-output cache, the circuit breaker and
the run timer."""

from __future__ import annotations

import respx
from langchain_core.messages import AIMessage, HumanMessage

from talent_scout.config import Thresholds as T
from talent_scout.graph.nodes.plan import prune_redundant_variants
from talent_scout.graph.nodes.process import needs_review
from talent_scout.graph.routing import PLANNED_TURN_ID, route_after_tools
from talent_scout.infra.cache import SqliteKV
from talent_scout.infra.ratelimit import SlidingWindowLimiter
from talent_scout.infra.timing import RunTimer
from talent_scout.llm.router import CircuitBreaker, LLMRouter, Provider, Structured
from talent_scout.schemas.plan import SearchPlan, SearchPlanDraft
from talent_scout.schemas.posting import FetchAttempt
from talent_scout.tools.adzuna import AdzunaClient

BASE = "https://api.adzuna.com/v1/api/jobs"


def plan(**kw) -> SearchPlan:
    base = dict(
        title_variants=["data analyst", "reporting analyst"], country_code="in", where="Delhi"
    )
    return SearchPlan(**{**base, **kw})


# ---- search precision ------------------------------------------------------------------------
@respx.mock
def test_title_only_search_sends_title_only_not_what():
    route = respx.get(f"{BASE}/in/search/1").respond(json={"count": 0, "results": []})
    c = AdzunaClient("id", "key", BASE, limiter=SlidingWindowLimiter(1000, 60))
    c.search(
        country="in",
        what="data analyst",
        where="Delhi",
        max_days_old=30,
        distance_km=50,
        max_results=50,
        title_only=True,
    )
    params = route.calls[0].request.url.params
    assert params["title_only"] == "data analyst" and "what" not in params


def test_redundant_variants_are_pruned_but_seniority_variant_kept():
    assert prune_redundant_variants(
        ["data analyst", "data reporting analyst", "business intelligence analyst"]
    ) == ["data analyst", "business intelligence analyst"]
    # the requested seniority must stay searchable
    assert prune_redundant_variants(["senior data analyst", "data analyst"], {"senior"}) == [
        "senior data analyst",
        "data analyst",
    ]
    assert prune_redundant_variants(["data analyst", "Data Analyst"]) == [
        "data analyst",
        "Data Analyst",
    ]  # exact duplicates are removed earlier, by the schema validator


def test_matching_titles_with_review_words_go_to_the_llm():
    assert needs_review("Data Analyst Intern", "Data Analyst")
    assert needs_review("Data Analyst Trainer - Online Course", "Data Analyst")
    assert needs_review("Manager, Data Analyst Team", "Data Analyst")
    assert not needs_review("Senior Data Analyst", "Data Analyst")
    # a word that is part of the requested role is not a warning sign
    assert not needs_review("Senior Product Manager", "Product Manager")


# ---- fetch round early stop -------------------------------------------------------------------
def _state(
    postings: int, last_new: int, searched: list[str], target=150, model_turn: bool = True
) -> dict:
    p = plan(target_postings=target)
    log = [
        FetchAttempt(
            round=0,
            source="agent",
            what=w,
            where="Delhi",
            country_code="in",
            max_days_old=30,
            distance_km=None,
        )
        for w in searched
    ]
    return {
        "plan": p,
        "postings": {str(i): None for i in range(postings)},
        "last_tools_new": last_new,
        "fetch_log": log,
        "tool_calls_this_round": len(searched),
        "broaden_count": 0,
        # the round's code-written planned turn, then (by default) a turn the model took itself
        "messages": [AIMessage("planned", id=f"{PLANNED_TURN_ID}-0")]
        + ([AIMessage("searching more", id="model-turn")] if model_turn else []),
    }


def test_round_ends_without_another_model_turn_when_nothing_more_to_gain():
    """After the model has taken its own turn, the round ends once more searching can't help."""
    both = ["data analyst", "reporting analyst"]
    assert route_after_tools(_state(160, 40, both)) == "process_postings"  # target reached
    assert route_after_tools(_state(30, 0, both)) == "process_postings"  # plan covered, no gain
    # a variant is still unsearched: give the model its turn even if the last call found nothing
    assert route_after_tools(_state(30, 0, ["data analyst"])) == "fetch_agent"
    assert route_after_tools(_state(30, 12, both)) == "fetch_agent"


def test_model_always_decides_after_the_planned_searches():
    """The planned searches never end a round by themselves: the model gets its turn even when
    they met the target or added nothing, unless the round's tool-call cap is used up."""
    both = ["data analyst", "reporting analyst"]
    assert route_after_tools(_state(160, 40, both, model_turn=False)) == "fetch_agent"
    assert route_after_tools(_state(30, 0, both, model_turn=False)) == "fetch_agent"
    capped = _state(160, 40, both, model_turn=False)
    capped["tool_calls_this_round"] = T.MAX_TOOL_CALLS_PER_ROUND
    assert route_after_tools(capped) == "process_postings"


# ---- LLM cache and circuit breaker -------------------------------------------------------------
def test_structured_answers_are_cached_per_prompt_and_model_chain(tmp_path):
    router = LLMRouter(
        roles={"reasoning": [Provider("fake/m", model=None)]},  # type: ignore[arg-type]
        cache=SqliteKV(tmp_path / "c.sqlite"),
        cache_ttl_s=3600,
    )
    calls = []
    draft = SearchPlanDraft(title_variants=["data analyst"], rationale="r")

    def fake(schema, messages, providers):
        calls.append(1)
        return Structured(draft, "fake/m", 1)

    router._structured = fake  # type: ignore[method-assign]
    msgs = [HumanMessage("Role: Data Analyst")]
    first = router.structured(SearchPlanDraft, msgs)
    second = router.structured(SearchPlanDraft, msgs)
    third = router.structured(SearchPlanDraft, [HumanMessage("Role: Nurse")])
    assert len(calls) == 2 and router.cache_hits == 1
    assert second.value == first.value and second.model == "fake/m (cached)"
    assert third.model == "fake/m"


def test_circuit_breaker_opens_after_repeated_failures_and_recovers():
    now = [0.0]
    b = CircuitBreaker(threshold=2, cooldown_s=30, clock=lambda: now[0])
    b.record(ok=False)
    assert b.available()
    b.record(ok=False)
    assert not b.available()
    now[0] = 31
    assert b.available()
    b.record(ok=True)
    assert b.available()


# ---- timing ----------------------------------------------------------------------------------
def test_run_timer_counts_parallel_workers_as_wall_clock():
    now = [0.0]
    t = RunTimer(clock=lambda: now[0])
    t.task_started("a", "analyse_batch")
    t.task_started("b", "analyse_batch")
    now[0] = 4
    t.task_finished("a")
    now[0] = 5
    t.task_finished("b")
    t.on_task_event({"id": "c", "name": "write_brief", "input": {}})
    now[0] = 7
    t.on_task_event({"id": "c", "name": "write_brief", "result": {}})
    assert t.by_stage() == {"analyse postings": 5.0, "write brief": 2.0}
    assert t.total() == 7.0


def test_parallel_first_turn_message_is_answered_in_call_order():
    """Several tool calls in one model turn: every call gets a reply, matched by id."""
    from talent_scout.graph.nodes.fetch import run_tools
    from tests.fakes import FakeJobs, make_postings

    class Ctx:
        jobs = FakeJobs(
            {
                "data analyst": make_postings(30),
                "reporting analyst": make_postings(5, prefix="r", title="Reporting Analyst"),
            }
        )

    class Runtime:
        context = Ctx()

    ai = AIMessage(
        content="",
        tool_calls=[
            {"name": "search_jobs", "id": "c1", "args": {"what": "data analyst"}},
            {"name": "search_jobs", "id": "c2", "args": {"what": "reporting analyst"}},
            {"name": "nope", "id": "c3", "args": {}},
        ],
    )
    out = run_tools({"plan": plan(), "messages": [ai], "postings": {}}, Runtime())  # type: ignore[arg-type]
    assert [m.tool_call_id for m in out["messages"]] == ["c1", "c2", "c3"]
    assert out["messages"][2].status == "error"
    assert out["last_tools_new"] == 35 and len(out["postings"]) == 35
    assert all(a.title_only for a in out["fetch_log"])
    assert all(call["title_only"] for call in Ctx.jobs.calls)
