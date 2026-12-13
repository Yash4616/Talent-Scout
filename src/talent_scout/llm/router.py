"""LLM access with fallbacks: the one place that knows about providers.

`structured()` is the robust structured-output path used by every node:
  for each provider in order (e.g. Groq -> OpenRouter -> NVIDIA):
      call with_structured_output(schema, include_raw=True)
      if parsing/validation fails: retry once on the same provider, feeding the error back
      if the provider errors (429 after SDK retries, 5xx, bad tool JSON): move to the next one
  if all fail: raise StructuredOutputError (callers degrade gracefully, never crash).

Nodes depend on the `LLM` protocol, not this class, so tests inject a scripted fake.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from talent_scout.config import Settings
from talent_scout.infra.cache import NullCache, SqliteKV
from talent_scout.infra.ratelimit import TokenWindowLimiter

log = logging.getLogger(__name__)
S = TypeVar("S", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Every provider failed to return valid output for a schema.

    `transient` is True when every provider failed on the connection itself (a network outage),
    not on the content: waiting and trying again is then worth it.
    """

    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


def _is_transport_error(exc: Exception) -> bool:
    name = type(exc).__name__
    return isinstance(exc, (ConnectionError, TimeoutError)) or name.endswith(
        ("ConnectionError", "TimeoutError", "Timeout", "TransportError", "ConnectError")
    )


class LLMUnavailableError(RuntimeError):
    """No provider could complete a tool-calling turn."""


@dataclass
class Structured:
    value: Any
    model: str
    attempts: int


class LLM(Protocol):
    def structured(
        self, schema: type[S], messages: list[BaseMessage], role: str = "reasoning"
    ) -> Structured: ...

    def with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool], role: str = "reasoning"
    ) -> tuple[AIMessage, str]: ...


class CircuitBreaker:
    """Stops sending requests to a provider that keeps failing.

    After `threshold` consecutive hard failures (exceptions, not schema mistakes) the provider is
    skipped for `cooldown_s`, so a provider whose daily quota is exhausted or that is down costs
    one or two failed calls per run instead of a timeout on every call. One success closes it.
    """

    def __init__(self, threshold: int = 3, cooldown_s: float = 90.0, clock=time.monotonic):
        self.threshold, self.cooldown_s, self._clock = threshold, cooldown_s, clock
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def available(self) -> bool:
        with self._lock:
            return self._clock() >= self._open_until

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = self._clock() + self.cooldown_s
                self._failures = 0


@dataclass
class Provider:
    label: str  # e.g. "groq/openai/gpt-oss-120b"
    model: BaseChatModel
    method: str = "function_calling"
    tpm: TokenWindowLimiter | None = None  # tokens-per-minute budget, where the provider has one
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)


# Rough token estimate before a call: ~3.5 characters per token for the prompt and schema, plus
# room for the answer (reasoning models also spend hidden reasoning tokens). The real usage
# reported by the API replaces this estimate afterwards.
OUTPUT_RESERVE_TOKENS = 1500
# When a model's per-minute token budget is full: wait only briefly if another provider can take
# the call (parallel batches spill over instead of queueing); wait longer for the last one.
SPILLOVER_WAIT_S = 3.0
LAST_PROVIDER_WAIT_S = 120.0

# The current run's time left, as a function read when a call would wait for token budget. The
# router is shared by every run in the process, so this per-run value is never stored on it: the
# session sets it in a context variable around each drive of the graph (LangGraph copies the
# context into its worker threads), and a call never waits past the run's time limit.
_TIME_LEFT: ContextVar[Callable[[], float | None] | None] = ContextVar(
    "talent_scout_llm_time_left", default=None
)


@contextmanager
def run_time_budget(time_left: Callable[[], float | None] | None) -> Iterator[None]:
    """Within this block, waits for token budget are capped at `time_left()` seconds."""
    token = _TIME_LEFT.set(time_left)
    try:
        yield
    finally:
        _TIME_LEFT.reset(token)


def _capped_wait(wait: float) -> tuple[float, bool]:
    """(the wait allowed, whether the run's time limit cut it short)."""
    time_left = _TIME_LEFT.get()
    left = time_left() if time_left is not None else None
    if left is None or left >= wait:
        return wait, False
    return max(0.0, left), True


# In the error of a call that failed fast rather than wait past the run's time limit; callers
# look for it to report the failure as a time-limit skip.
PAST_TIME_LIMIT = "not waiting past the run time limit"


def _budget_full(provider: Provider, capped: bool) -> str:
    if capped:
        return f"{provider.label}: tokens-per-minute budget full; {PAST_TIME_LIMIT}"
    return f"{provider.label}: tokens-per-minute budget full"


def _estimate_tokens(messages: list[BaseMessage], extra: Any = None) -> int:
    chars = sum(len(str(m.content)) for m in messages)
    if extra is not None:
        chars += len(json.dumps(extra, default=str))
    prompt = int(chars / 3.5)
    # The answer scales with the prompt (a batch of 8 postings gets 8 extractions); a flat
    # reserve over-books small calls and makes parallel batches wait for budget they won't use.
    return prompt + min(OUTPUT_RESERVE_TOKENS, 400 + prompt // 3)


def _usage(message: Any) -> int | None:
    meta = getattr(message, "usage_metadata", None) or {}
    return meta.get("total_tokens")


CACHE_NS = "llm-structured"


def _cache_key(schema: type[BaseModel], messages: list[BaseMessage], chain: list[str]) -> str:
    # The messages carry the full prompt text, so any prompt change is a new key on its own; a
    # global version here would also discard answers whose prompts did not change.
    payload = json.dumps(
        [
            schema.__name__,
            schema.model_json_schema(),
            chain,
            [(m.type, str(m.content)) for m in messages],
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class LLMRouter:
    roles: dict[str, list[Provider]]
    max_parse_retries: int = 1
    failures: list[str] = field(default_factory=list)
    cache: SqliteKV | NullCache = field(default_factory=NullCache)
    cache_ttl_s: float = 0
    cache_hits: int = 0

    def _providers(self, role: str) -> list[Provider]:
        providers = self.roles.get(role) or self.roles.get("reasoning") or []
        if not providers:
            raise StructuredOutputError("no LLM provider configured (set GROQ_API_KEY)")
        return providers

    def structured(
        self, schema: type[S], messages: list[BaseMessage], role: str = "reasoning"
    ) -> Structured:
        providers = self._providers(role)
        key = None
        if self.cache_ttl_s > 0:
            key = _cache_key(schema, messages, [p.label for p in providers])
            hit = self.cache.get(CACHE_NS, key, self.cache_ttl_s)
            if hit is not None:
                try:
                    value = schema.model_validate(hit["value"])
                except Exception:  # schema changed since it was cached: ignore the entry
                    value = None
                if value is not None:
                    self.cache_hits += 1
                    return Structured(value, f"{hit['model']} (cached)", 0)
        result = self._structured(schema, messages, providers)
        if key is not None:
            self.cache.set(
                CACHE_NS,
                key,
                {"value": result.value.model_dump(mode="json"), "model": result.model},
            )
        return result

    def _structured(
        self, schema: type[S], messages: list[BaseMessage], providers: list[Provider]
    ) -> Structured:
        attempts = 0
        errors: list[str] = []
        transport_only = True
        live = [p for p in providers if p.breaker.available()] or providers
        for pos, provider in enumerate(live):
            runnable = provider.model.with_structured_output(
                schema, method=provider.method, include_raw=True
            )
            convo = list(messages)
            for _ in range(self.max_parse_retries + 1):
                attempts += 1
                handle = None
                if provider.tpm is not None:
                    # wait longer when there is no other provider to fall back to, but never
                    # past the run's time limit
                    wait, capped = _capped_wait(
                        LAST_PROVIDER_WAIT_S if pos == len(live) - 1 else SPILLOVER_WAIT_S
                    )
                    handle = provider.tpm.acquire(
                        _estimate_tokens(convo, schema.model_json_schema()), max_wait=wait
                    )
                    if handle is None:
                        errors.append(_budget_full(provider, capped))
                        transport_only = False  # waiting and retrying would pass the limit
                        break
                try:
                    out = runnable.invoke(convo)
                except Exception as exc:  # provider/transport failure -> next provider
                    provider.breaker.record(ok=False)
                    errors.append(f"{provider.label}: {type(exc).__name__}: {str(exc)[:160]}")
                    transport_only = transport_only and _is_transport_error(exc)
                    break
                provider.breaker.record(ok=True)
                if provider.tpm is not None:
                    provider.tpm.settle(handle, _usage(out.get("raw")))
                parsed, error = out.get("parsed"), out.get("parsing_error")
                if parsed is not None and error is None:
                    return Structured(parsed, provider.label, attempts)
                if error is None:  # the model answered in prose instead of the schema
                    error = "no structured answer was returned; answer only in the required format"
                errors.append(f"{provider.label}: invalid output: {str(error)[:160]}")
                transport_only = False
                convo = list(messages) + [
                    HumanMessage(
                        "Your previous answer did not match the required schema: "
                        f"{str(error)[:400]}\nReturn a corrected answer that satisfies the schema exactly."
                    )
                ]
        self.failures[:] = (self.failures + errors)[-50:]  # shared router: keep it bounded
        log.warning("structured output failed for %s: %s", schema.__name__, errors)
        raise StructuredOutputError(
            "; ".join(errors[-3:]), transient=bool(errors) and transport_only
        )

    def with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool], role: str = "reasoning"
    ) -> tuple[AIMessage, str]:
        errors = []
        providers = self._providers(role)
        live = [p for p in providers if p.breaker.available()] or providers
        for pos, provider in enumerate(live):
            handle = None
            if provider.tpm is not None:
                wait, capped = _capped_wait(
                    LAST_PROVIDER_WAIT_S if pos == len(live) - 1 else SPILLOVER_WAIT_S
                )
                handle = provider.tpm.acquire(
                    _estimate_tokens(messages, [t.args for t in tools]), max_wait=wait
                )
                if handle is None:
                    errors.append(_budget_full(provider, capped))
                    continue
            try:
                msg = provider.model.bind_tools(tools).invoke(messages)
                provider.breaker.record(ok=True)
                if provider.tpm is not None:
                    provider.tpm.settle(handle, _usage(msg))
                return msg, provider.label
            except Exception as exc:
                provider.breaker.record(ok=False)
                errors.append(f"{provider.label}: {type(exc).__name__}: {str(exc)[:160]}")
        self.failures[:] = (self.failures + errors)[-50:]
        raise LLMUnavailableError("; ".join(errors[-3:]))

    # --- construction ----------------------------------------------------------------------
    @classmethod
    def from_settings(cls, s: Settings, cache: SqliteKV | NullCache | None = None) -> LLMRouter:
        def limiter() -> InMemoryRateLimiter:
            return InMemoryRateLimiter(
                requests_per_second=s.llm_requests_per_second,
                check_every_n_seconds=0.1,
                max_bucket_size=2,
            )

        # Fallback order by measured speed (docs/phase0_model_probe.md): NVIDIA's 30B model
        # answers in about a second; OpenRouter's free 550B model takes 4-12 s and has a small
        # daily quota, so it is the last resort.
        fallbacks: list[Provider] = []
        if s.nvidia_api_key and s.nvidia_model:
            fallbacks.append(
                _openai_compatible(
                    "nvidia",
                    s.nvidia_model,
                    s.nvidia_base_url,
                    s.nvidia_api_key,
                    limiter(),
                    s.structured_method,
                )
            )
        if s.openrouter_api_key and s.openrouter_model:
            fallbacks.append(
                _openai_compatible(
                    "openrouter",
                    s.openrouter_model,
                    s.openrouter_base_url,
                    s.openrouter_api_key,
                    limiter(),
                    s.structured_method,
                )
            )
        primary: list[Provider] = []
        extraction: list[Provider] = []
        if s.groq_api_key:
            # Groq's free-tier token limit is per model, so each model gets its own budget.
            def budget() -> TokenWindowLimiter | None:
                tpm = s.groq_tokens_per_minute
                return TokenWindowLimiter(tpm) if tpm > 0 else None

            primary.append(
                _groq(
                    s.primary_model,
                    s.groq_api_key,
                    limiter(),
                    s.structured_method,
                    budget(),
                    s.primary_reasoning_effort,
                )
            )
            if s.extraction_model and s.extraction_model != s.primary_model:
                extraction.append(
                    _groq(
                        s.extraction_model,
                        s.groq_api_key,
                        limiter(),
                        s.structured_method,
                        budget(),
                        s.extraction_reasoning_effort,
                    )
                )
        return cls(
            roles={
                "reasoning": primary + fallbacks,
                # extraction: small fast model, then the fast fallback, then the primary (whose
                # token budget the brief writer needs), then the rest
                "extraction": extraction + fallbacks[:1] + primary + fallbacks[1:],
            },
            max_parse_retries=s.llm_max_parse_retries,
            cache=cache or NullCache(),
            cache_ttl_s=s.llm_cache_ttl_s if cache is not None else 0,
        )


def _groq(
    model: str,
    key: str,
    limiter: InMemoryRateLimiter,
    method: str,
    tpm: TokenWindowLimiter | None = None,
    reasoning_effort: str | None = None,
) -> Provider:
    from langchain_groq import ChatGroq

    extra = (
        {"reasoning_effort": reasoning_effort} if reasoning_effort and "gpt-oss" in model else {}
    )
    llm = ChatGroq(
        model=model,
        api_key=key,
        temperature=0,
        max_retries=1,  # one retry for a blip; the router falls back
        timeout=60,
        rate_limiter=limiter,
        **extra,
    )
    return Provider(f"groq/{model}", llm, method, tpm)


def _openai_compatible(
    name: str, model: str, base_url: str, key: str, limiter: InMemoryRateLimiter, method: str
) -> Provider:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=key,
        temperature=0,
        max_retries=1,  # one retry for a blip; the router falls back
        timeout=60,
        rate_limiter=limiter,
    )
    return Provider(f"{name}/{model}", llm, method)
