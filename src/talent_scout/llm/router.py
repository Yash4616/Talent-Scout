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

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from talent_scout.config import Settings

log = logging.getLogger(__name__)
S = TypeVar("S", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Every provider failed to return valid output for a schema."""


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


@dataclass
class Provider:
    label: str  # e.g. "groq/llama-3.3-70b-versatile"
    model: BaseChatModel
    method: str = "function_calling"


@dataclass
class LLMRouter:
    roles: dict[str, list[Provider]]
    max_parse_retries: int = 1
    failures: list[str] = field(default_factory=list)

    def _providers(self, role: str) -> list[Provider]:
        providers = self.roles.get(role) or self.roles.get("reasoning") or []
        if not providers:
            raise StructuredOutputError("no LLM provider configured (set GROQ_API_KEY)")
        return providers

    def structured(
        self, schema: type[S], messages: list[BaseMessage], role: str = "reasoning"
    ) -> Structured:
        attempts = 0
        errors: list[str] = []
        for provider in self._providers(role):
            runnable = provider.model.with_structured_output(
                schema, method=provider.method, include_raw=True
            )
            convo = list(messages)
            for _ in range(self.max_parse_retries + 1):
                attempts += 1
                try:
                    out = runnable.invoke(convo)
                except Exception as exc:  # provider/transport failure -> next provider
                    errors.append(f"{provider.label}: {type(exc).__name__}: {str(exc)[:160]}")
                    break
                parsed, error = out.get("parsed"), out.get("parsing_error")
                if parsed is not None and error is None:
                    return Structured(parsed, provider.label, attempts)
                if error is None:  # the model answered in prose instead of the schema
                    error = "no structured answer was returned; answer only in the required format"
                errors.append(f"{provider.label}: invalid output: {str(error)[:160]}")
                convo = list(messages) + [
                    HumanMessage(
                        "Your previous answer did not match the required schema: "
                        f"{str(error)[:400]}\nReturn a corrected answer that satisfies the schema exactly."
                    )
                ]
        self.failures.extend(errors)
        log.warning("structured output failed for %s: %s", schema.__name__, errors)
        raise StructuredOutputError("; ".join(errors[-3:]))

    def with_tools(
        self, messages: list[BaseMessage], tools: list[BaseTool], role: str = "reasoning"
    ) -> tuple[AIMessage, str]:
        errors = []
        for provider in self._providers(role):
            try:
                msg = provider.model.bind_tools(tools).invoke(messages)
                return msg, provider.label
            except Exception as exc:
                errors.append(f"{provider.label}: {type(exc).__name__}: {str(exc)[:160]}")
        self.failures.extend(errors)
        raise LLMUnavailableError("; ".join(errors[-3:]))

    # --- construction ----------------------------------------------------------------------
    @classmethod
    def from_settings(cls, s: Settings) -> LLMRouter:
        def limiter() -> InMemoryRateLimiter:
            return InMemoryRateLimiter(
                requests_per_second=s.llm_requests_per_second,
                check_every_n_seconds=0.1,
                max_bucket_size=2,
            )

        fallbacks: list[Provider] = []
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
        primary: list[Provider] = []
        extraction: list[Provider] = []
        if s.groq_api_key:
            primary.append(_groq(s.primary_model, s.groq_api_key, limiter(), s.structured_method))
            if s.extraction_model and s.extraction_model != s.primary_model:
                extraction.append(
                    _groq(s.extraction_model, s.groq_api_key, limiter(), s.structured_method)
                )
        return cls(
            roles={
                "reasoning": primary + fallbacks,
                # extraction: small fast model first, then the primary, then fallbacks
                "extraction": extraction + primary + fallbacks,
            },
            max_parse_retries=s.llm_max_parse_retries,
        )


def _groq(model: str, key: str, limiter: InMemoryRateLimiter, method: str) -> Provider:
    from langchain_groq import ChatGroq

    llm = ChatGroq(
        model=model, api_key=key, temperature=0, max_retries=2, timeout=60, rate_limiter=limiter
    )
    return Provider(f"groq/{model}", llm, method)


def _openai_compatible(
    name: str, model: str, base_url: str, key: str, limiter: InMemoryRateLimiter, method: str
) -> Provider:
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=key,
        temperature=0,
        max_retries=2,
        timeout=60,
        rate_limiter=limiter,
    )
    return Provider(f"{name}/{model}", llm, method)
