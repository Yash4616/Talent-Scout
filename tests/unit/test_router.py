"""The LLM router's retry-with-feedback and provider fallback, using fake chat models."""

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from talent_scout.llm.router import LLMRouter, Provider, StructuredOutputError


class Out(BaseModel):
    answer: int


class ScriptedStructured:
    """Mimics with_structured_output(include_raw=True) by replaying scripted results."""

    def __init__(self, results: list[Any]):
        self.results = results
        self.seen: list[list] = []

    def invoke(self, messages):
        self.seen.append(messages)
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeModel:
    def __init__(self, results):
        self.runnable = ScriptedStructured(results)

    def with_structured_output(self, schema, method, include_raw):
        assert include_raw is True
        return self.runnable


def ok(v):
    return {"raw": AIMessage(""), "parsed": Out(answer=v), "parsing_error": None}


def bad(msg="answer: field required"):
    return {"raw": AIMessage("prose"), "parsed": None, "parsing_error": ValueError(msg)}


def test_malformed_output_is_retried_with_the_error_fed_back():
    primary = FakeModel([bad(), ok(42)])
    router = LLMRouter({"reasoning": [Provider("p", primary)]}, max_parse_retries=1)
    res = router.structured(Out, [HumanMessage("q")])
    assert res.value.answer == 42 and res.attempts == 2 and res.model == "p"
    feedback = primary.runnable.seen[1][-1].content
    assert "did not match the required schema" in feedback and "field required" in feedback


def test_provider_error_falls_back_to_next_provider():
    primary = FakeModel([RuntimeError("429 rate limited")])
    fallback = FakeModel([ok(7)])
    router = LLMRouter({"reasoning": [Provider("p", primary), Provider("f", fallback)]})
    res = router.structured(Out, [HumanMessage("q")])
    assert res.value.answer == 7 and res.model == "f"


def test_prose_instead_of_schema_counts_as_malformed():
    primary = FakeModel([{"raw": AIMessage("hi"), "parsed": None, "parsing_error": None}, ok(1)])
    router = LLMRouter({"reasoning": [Provider("p", primary)]})
    assert router.structured(Out, [HumanMessage("q")]).value.answer == 1


def test_all_providers_failing_raises_a_typed_error():
    router = LLMRouter({"reasoning": [Provider("p", FakeModel([bad(), bad()]))]})
    with pytest.raises(StructuredOutputError):
        router.structured(Out, [HumanMessage("q")])
    assert router.failures


def test_no_provider_configured():
    with pytest.raises(StructuredOutputError, match="GROQ_API_KEY"):
        LLMRouter({}).structured(Out, [HumanMessage("q")])


def test_with_tools_falls_back():
    class Broken:
        def bind_tools(self, tools):
            raise RuntimeError("down")

    class Working:
        def bind_tools(self, tools):
            return GenericFakeChatModel(messages=iter([AIMessage("done")]))

    good = Working()
    router = LLMRouter({"reasoning": [Provider("a", Broken()), Provider("b", good)]})
    msg, label = router.with_tools([HumanMessage("go")], [])
    assert msg.content == "done" and label == "b"


def test_token_budget_waits_then_gives_up_and_settles_actual_usage():
    from talent_scout.infra.ratelimit import TokenWindowLimiter

    clock = {"t": 0.0}
    slept = []

    def sleep(s):
        slept.append(s)
        clock["t"] += s

    lim = TokenWindowLimiter(1000, sleep=sleep, clock=lambda: clock["t"])
    first = lim.acquire(800)
    assert first is not None and not slept
    assert lim.acquire(800, max_wait=10) is None  # budget full and the window won't clear in 10s
    lim.settle(first, 100)  # the call actually used far less than estimated
    assert lim.acquire(800, max_wait=10) is not None
    big = TokenWindowLimiter(100, sleep=sleep, clock=lambda: clock["t"])
    assert big.acquire(5000) is not None  # larger than the budget: allowed when the window is empty
