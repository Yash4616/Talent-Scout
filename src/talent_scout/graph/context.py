"""Run-scoped dependencies, injected through LangGraph's runtime context.

Nodes receive them as `runtime.context`, so tests swap in a scripted LLM and a fake jobs client
without monkeypatching, and nothing unserialisable ever enters the checkpointed state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from talent_scout.infra.cache import NullCache, SqliteKV
from talent_scout.infra.fx import get_rate
from talent_scout.infra.timing import RunTimer
from talent_scout.llm.router import LLM
from talent_scout.schemas.stats import FxNote
from talent_scout.tools.adzuna import SearchResult


class JobsClient(Protocol):
    def search(
        self,
        *,
        country: str,
        what: str,
        where: str | None,
        max_days_old: int,
        distance_km: int | None,
        max_results: int,
        title_only: bool = False,
    ) -> SearchResult: ...


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class ScoutContext:
    llm: LLM
    jobs: JobsClient
    cache: SqliteKV | NullCache = field(default_factory=NullCache)
    fx_lookup: Callable[[str, str], FxNote | None] = get_rate
    now: Callable[[], datetime] = _utcnow
    review_plan: bool | None = None  # per-run override of the stored preference
    timer: RunTimer = field(default_factory=RunTimer)  # fed by the session from task events
