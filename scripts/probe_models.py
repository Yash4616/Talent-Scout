"""Phase 0: find out which models really support what this agent needs, instead of assuming.

For every configured provider it:
  1. lists the models the provider actually serves today (model names drift and get retired);
  2. for each candidate model, tests
       a) tool calling  — does bind_tools() produce a well-formed tool call?
       b) structured output via method="function_calling"
       c) structured output via method="json_schema"
     and records pass/fail, latency and the error text.
Results are written to docs/phase0_model_probe.md so model choices in config are evidence-based.

Usage:
  uv run python scripts/probe_models.py --list                 # just list available models
  uv run python scripts/probe_models.py groq:llama-3.3-70b-versatile openrouter:<model> ...
Cost: about 3 small requests per model.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from talent_scout.config import get_settings  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "phase0_model_probe.md"


class ParsedRequest(BaseModel):
    """Probe schema: mirrors the shape of the real intake schema (nested + enum + nullable)."""

    role: str = Field(description="Job role as stated")
    city: str | None = Field(description="City if stated, else null")
    region: str | None = Field(description="State/region if stated, else null")
    seniority: str | None = Field(description="junior|mid|senior|lead, or null if not stated")
    is_ambiguous: bool
    ambiguity_reasons: list[str]


@tool
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30) -> str:
    """Search job postings. country is a 2-letter Adzuna code such as 'us' or 'in'."""
    return "ok"


def make_model(provider: str, model: str):
    s = get_settings()
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=s.groq_api_key, temperature=0, max_retries=1)
    from langchain_openai import ChatOpenAI

    base, key = {
        "openrouter": (s.openrouter_base_url, s.openrouter_api_key),
        "nvidia": (s.nvidia_base_url, s.nvidia_api_key),
    }[provider]
    return ChatOpenAI(model=model, base_url=base, api_key=key, temperature=0, max_retries=1)


def list_models(provider: str) -> list[str]:
    s = get_settings()
    url, key = {
        "groq": ("https://api.groq.com/openai/v1/models", s.groq_api_key),
        "openrouter": (f"{s.openrouter_base_url}/models", s.openrouter_api_key),
        "nvidia": (f"{s.nvidia_base_url}/models", s.nvidia_api_key),
    }[provider]
    if not key:
        return []
    resp = httpx.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=20)
    resp.raise_for_status()
    items = resp.json().get("data", [])
    if provider == "openrouter":  # keep only free models
        items = [m for m in items if str(m.get("id", "")).endswith(":free")]
    return sorted(m["id"] for m in items)


def timed(fn):
    start = time.perf_counter()
    try:
        ok, detail = fn()
    except Exception as exc:  # the probe's whole point is to capture failures
        ok, detail = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    return ok, detail, time.perf_counter() - start


def probe(provider: str, model: str) -> dict:
    llm = make_model(provider, model)
    prompt = "Hiring request: 'Senior Engineer, Texas'. Parse it."

    def tool_call():
        msg = llm.bind_tools([search_jobs]).invoke(
            "Find software engineer jobs in Austin, US from the last 30 days. Use the tool."
        )
        calls = getattr(msg, "tool_calls", [])
        ok = bool(calls) and calls[0]["name"] == "search_jobs" and "what" in calls[0]["args"]
        return ok, str(calls)[:200]

    def structured(method: str):
        def run():
            out = llm.with_structured_output(ParsedRequest, method=method).invoke(prompt)
            return isinstance(out, ParsedRequest), repr(out)[:200]

        return run

    return {
        "tool_calling": timed(tool_call),
        "structured_function_calling": timed(structured("function_calling")),
        "structured_json_schema": timed(structured("json_schema")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="provider:model pairs")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list or not args.models:
        for p in ("groq", "openrouter", "nvidia"):
            try:
                print(f"\n## {p}\n" + "\n".join(list_models(p)))
            except Exception as exc:
                print(f"\n## {p}: listing failed: {exc}")
        return

    lines = [
        "# Phase 0 model probe results\n",
        "| provider:model | test | pass | latency s | detail |",
        "|---|---|---|---|---|",
    ]
    for spec in args.models:
        provider, model = spec.split(":", 1)
        for test, (ok, detail, secs) in probe(provider, model).items():
            row = f"| {spec} | {test} | {'PASS' if ok else 'FAIL'} | {secs:.1f} | {detail.replace('|', '/')} |"
            print(row)
            lines.append(row)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
