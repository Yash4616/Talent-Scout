"""Runtime settings (from .env) and the tunable thresholds the agent's decisions depend on.

Thresholds live here, not scattered through nodes, so each one can be explained and changed in
one place. Values marked PROVISIONAL are reasoned defaults that have not yet been calibrated on
real Adzuna data (Phase 0); README.md#thresholds explains each one.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from pydantic_settings import BaseSettings, SettingsConfigDict

# The repo's .env, found from this file, so commands work from any directory; a .env in the
# working directory (read second) still overrides it.
PROJECT_ENV = Path(__file__).resolve().parents[2] / ".env"

# Run-level time limit, in seconds of ACTIVE run time (time spent waiting for a human at a pause
# is not counted). Measured runs take 100-180 s (docs/AUDIT_2026-12-13.md, H1); past the limit,
# batches not yet sent to the LLM are skipped and reported, and the brief text comes from the
# deterministic template, so a run stuck behind rate-limited providers still ends with a brief.
# Override with RUN_TIME_LIMIT_S in .env; 0 disables it.
RUN_TIME_LIMIT_S = 300.0

# How many relevant postings are read in depth (skills, work mode, pay stated only in the text).
# Reading is the slow step: on the free tiers each posting costs ~1 s of rate-limited LLM time.
# Above this size a reproducible random sample is read; 120 keeps the 95% Wilson interval of any
# share within +/-9 points (1.96 * sqrt(0.25 / 120)), inside the High-confidence half-width
# (Thresholds.PROP_HIGH_MAX_HALFWIDTH), and confidence tags use the sample's own size. Counts,
# employers, freshness and structured pay still use every relevant posting.
# Override with ANALYSIS_SAMPLE_SIZE in .env; 0 reads every relevant posting.
ANALYSIS_SAMPLE_SIZE = 120


class Settings(BaseSettings):
    # env_ignore_empty: a blank `PRIMARY_MODEL=` line copied from .env.example keeps the default
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    # Jobs API
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"
    adzuna_calls_per_minute: int = 20  # stays under the reported 25/min default key limit
    http_timeout_s: float = 20.0
    cache_dir: str = "data/cache"
    adzuna_cache_ttl_s: int = 6 * 3600

    # LLM providers (Groq primary; OpenAI-compatible fallbacks)
    groq_api_key: str = ""
    openrouter_api_key: str = ""
    nvidia_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # Chosen from scripts/probe_models.py results (docs/phase0_model_probe.md, 2026-12-13): each
    # passed tool calling and both structured-output methods. All are free tiers. Groq limits
    # (from its response headers): 1,000 requests/day and 8,000 tokens/minute PER MODEL, so the
    # bulk extraction work runs on a different model from the reasoning steps.
    primary_model: str = "openai/gpt-oss-120b"
    extraction_model: str = "openai/gpt-oss-20b"
    openrouter_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    nvidia_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    # "function_calling" has the broadest support; switch to "json_schema" per probe results.
    structured_method: str = "function_calling"
    # Groq free tier: 8,000 tokens/minute per model (response headers, 2026-12-13); keep headroom
    # for estimation error. 0 disables the token budget (e.g. on a paid tier).
    groq_tokens_per_minute: int = 7000
    llm_requests_per_second: float = 0.4  # ~24 RPM per provider, under Groq's ~30 RPM free tier
    llm_max_parse_retries: int = 1
    # gpt-oss models think before answering; "low" cuts their hidden reasoning tokens (and so
    # latency and the per-minute token budget) for the simple, high-volume extraction and
    # relevance calls. Planning and the brief keep "medium". Ignored for other models.
    primary_reasoning_effort: str = "medium"
    extraction_reasoning_effort: str = "low"
    # Structured LLM answers are cached by (prompt, schema, model chain): an identical re-run,
    # e.g. a demo of a request already tried, reuses them. 0 disables.
    llm_cache_ttl_s: int = 24 * 3600
    # Active seconds a run may take before it stops starting LLM work (see RUN_TIME_LIMIT_S)
    run_time_limit_s: float = RUN_TIME_LIMIT_S
    # Relevant postings read in depth before sampling starts (see ANALYSIS_SAMPLE_SIZE)
    analysis_sample_size: int = ANALYSIS_SAMPLE_SIZE

    # Where the graph keeps checkpoints and long-term memory
    checkpoint_db: str = "data/checkpoints.sqlite"
    store_db: str = "data/store.sqlite"


class Thresholds:
    # --- routing ---
    MIN_RELEVANT_POSTINGS = 30  # "enough postings" gate; same floor as High-confidence salary
    MAX_BROADENS = 2  # spec: broaden at most twice
    MAX_CLARIFY_ROUNDS = 2  # one question round + one follow-up for vague answers
    MAX_TOOL_CALLS_PER_ROUND = 10  # the plan's variants (up to 8 after broadening) + 2 more
    MAX_BRIEF_ATTEMPTS = 2  # LLM attempts before the deterministic template brief

    # --- batching / token budget (Groq free tier is ~8K tokens/min) ---
    BATCH_TOKEN_BUDGET = 1_600  # estimated input tokens per analysis batch
    DESCRIPTION_CHAR_LIMIT = 1_500
    TITLE_BATCH_SIZE = 30
    MAX_PAGES_PER_TOOL_CALL = 4  # 50 results per page

    # --- confidence: proportions (Wilson 95% CI half-width) ---
    PROP_HIGH_MIN_N = 40
    PROP_HIGH_MAX_HALFWIDTH = 0.10
    PROP_MED_MIN_N = 15
    PROP_MED_MAX_HALFWIDTH = 0.20
    # A skill share also needs enough mentions: "2 of 34 postings" is an anecdote, whatever its
    # interval says. Below SKILL_MIN_POSTINGS a skill is not reported or recommended at all.
    SKILL_MIN_POSTINGS = 3
    SKILL_MED_MIN_K = 5
    SKILL_HIGH_MIN_K = 15
    # Work mode: most snippets never state one, so "0% offer remote" over 83 postings of which 3
    # say anything is not a High-confidence finding. Below WORK_MODE_MIN_STATED postings that
    # state a mode it is Low; while fewer than this share of postings state one, at most Medium.
    WORK_MODE_MIN_STATED = 15
    WORK_MODE_HIGH_MIN_STATED_SHARE = 0.5

    # --- confidence: salary median (bootstrap 95% CI half-width relative to the median) ---
    SAL_HIGH_MIN_K = 30
    SAL_HIGH_MAX_REL_HALFWIDTH = 0.10
    SAL_MED_MIN_K = 10
    SAL_MED_MAX_REL_HALFWIDTH = 0.25
    SAL_CONVERTED_CAP_SHARE = 0.30  # cap at Medium if >30% of salaries were period-converted
    SAL_OUTLIER_MIN_K = 8  # Tukey fences only with enough points to estimate an IQR

    # --- hiring outlook rubric: PROVISIONAL, calibrate on Phase 0 data ---
    OUTLOOK_HIGH_WEEKLY = 25.0  # relevant postings per week
    OUTLOOK_MED_WEEKLY = 8.0
    OUTLOOK_BROAD_EMPLOYERS = 20
    OUTLOOK_MAX_TOP5_SHARE = 0.40
    OUTLOOK_FRESH_SHARE = 0.40  # share posted in the last 7 days
    OUTLOOK_HARD_MIN_POINTS = 4
    OUTLOOK_COMPETITIVE_MIN_POINTS = 2

    TOP_SKILLS = 10
    TOP_EMPLOYERS = 5


@lru_cache
def get_settings() -> Settings:
    _export_tracing_env()
    return Settings(_env_file=env_files())


def env_files() -> tuple[str, ...]:
    """The repo's .env, then one in the working directory (which wins). Read at call time so
    tests can point PROJECT_ENV elsewhere."""
    return (str(PROJECT_ENV), ".env")


def _export_tracing_env(path: str | None = None) -> None:
    """pydantic-settings reads .env into Settings only, but LangSmith tracing reads os.environ.
    Export just the LANGSMITH_*/LANGCHAIN_* lines; API keys stay inside Settings."""
    path = path or next((p for p in reversed(env_files()) if Path(p).exists()), ".env")
    for key, value in dotenv_values(path).items():
        if key.startswith(("LANGSMITH_", "LANGCHAIN_")) and value and key not in os.environ:
            os.environ[key] = value
