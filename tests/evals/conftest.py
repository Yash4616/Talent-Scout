"""Live prompt evals: real models, hand-labelled golden cases, measured pass rates.

Run:  uv run pytest tests/evals -m llm -v
Every case is its own test, so a miss shows up as a failed test with the model's actual answer.
The session also writes docs/eval_results.md (per-suite pass rates and every miss), which is
where the numbers quoted in WRITEUP.md come from. Without GROQ_API_KEY every test is skipped
and the report is left untouched.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from talent_scout.config import Settings
from talent_scout.llm.router import LLMRouter
from talent_scout.prompts import PROMPT_VERSION
from tests.evals.report import RECORDS, Record

REPORT = Path(__file__).resolve().parents[2] / "docs" / "eval_results.md"


@pytest.fixture(scope="session")
def settings() -> Settings:
    s = Settings()
    if not s.groq_api_key:
        pytest.skip("GROQ_API_KEY not set: live evals skipped")
    return s


@pytest.fixture(scope="session")
def router(settings) -> LLMRouter:
    # one router for the whole session so its rate limiters are shared across tests
    return LLMRouter.from_settings(settings)


@pytest.fixture(scope="session")
def runtime(router):
    """Node functions only read runtime.context.llm in the paths the evals exercise."""
    return SimpleNamespace(context=SimpleNamespace(llm=router))


def pytest_sessionfinish(session, exitstatus):
    if not RECORDS:
        return
    s = Settings()
    by_suite: dict[str, list[Record]] = defaultdict(list)
    for r in RECORDS:
        by_suite[r.suite].append(r)
    lines = [
        "# Live prompt eval results",
        "",
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} by `pytest tests/evals -m llm`. "
        f"Prompt version `{PROMPT_VERSION}`.",
        f"Models: reasoning `{s.primary_model}`, extraction `{s.extraction_model}`, "
        f"structured method `{s.structured_method}`, fallbacks: "
        f"{', '.join(x for x in (s.openrouter_model if s.openrouter_api_key else None, s.nvidia_model if s.nvidia_api_key else None) if x) or 'none'}.",
        "",
        "Single run, so rates carry sampling noise; small suites (n<20) are indicative only.",
        "",
        "| Suite | Passed | Total | Rate |",
        "|---|---|---|---|",
    ]
    for suite, recs in by_suite.items():
        ok = sum(r.passed for r in recs)
        lines.append(f"| {suite} | {ok} | {len(recs)} | {ok / len(recs):.0%} |")
    lines += ["", "## Misses", ""]
    misses = [r for r in RECORDS if not r.passed]
    if not misses:
        lines.append("None.")
    for r in misses:
        lines.append(f"- **{r.suite} / {r.case}**: {r.detail}")
    lines += ["", "## All cases", "", "| Suite | Case | Result | Detail |", "|---|---|---|---|"]
    for r in RECORDS:
        detail = r.detail.replace("|", "\\|").replace("\n", " ")[:200]
        lines.append(f"| {r.suite} | {r.case} | {'pass' if r.passed else 'FAIL'} | {detail} |")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
