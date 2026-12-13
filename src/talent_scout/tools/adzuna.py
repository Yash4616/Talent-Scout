"""Adzuna jobs API: an HTTP client and the `search_jobs` LangChain tool the agent calls.

Failure handling:
- 429 / timeouts / 5xx / network errors: retried with exponential backoff, honouring Retry-After.
- 401/403 (bad keys) and 400 (bad query): fail fast, no retries. Retrying can't fix them.
- If a later page fails, the postings already fetched are kept and the error is reported.
The tool never raises to the model. Errors come back as text so the model can adapt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from talent_scout.config import Settings, Thresholds
from talent_scout.infra.cache import NullCache, SqliteKV
from talent_scout.infra.ratelimit import SlidingWindowLimiter
from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.posting import Posting

# httpx logs every request URL at INFO, and Adzuna takes app_id/app_key as query parameters:
# keep those lines out of any log, whatever level the application configures.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
PER_PAGE = 50
RETRYABLE = {"rate_limited", "timeout", "server", "network"}


class AdzunaError(Exception):
    def __init__(self, kind: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


@dataclass
class SearchResult:
    what: str
    postings: list[Posting] = field(default_factory=list)
    total_available: int | None = None
    pages_fetched: int = 0
    malformed: int = 0
    error: str | None = None


class AdzunaClient:
    def __init__(
        self,
        app_id: str,
        app_key: str,
        base_url: str = "https://api.adzuna.com/v1/api/jobs",
        *,
        timeout_s: float = 20.0,
        cache: SqliteKV | NullCache | None = None,
        cache_ttl_s: float = 6 * 3600,
        limiter: SlidingWindowLimiter | None = None,
        http: httpx.Client | None = None,
        max_attempts: int = 4,
        sleep=time.sleep,
    ):
        self.app_id, self.app_key, self.base_url = app_id, app_key, base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.cache = cache or NullCache()
        self.cache_ttl_s = cache_ttl_s
        self.limiter = limiter or SlidingWindowLimiter(20, 60)
        self.http = http or httpx.Client()
        self.max_attempts = max_attempts
        self._sleep = sleep

    @classmethod
    def from_settings(cls, s: Settings, cache: SqliteKV | NullCache | None = None) -> AdzunaClient:
        return cls(
            s.adzuna_app_id,
            s.adzuna_app_key,
            s.adzuna_base_url,
            timeout_s=s.http_timeout_s,
            cache=cache,
            cache_ttl_s=s.adzuna_cache_ttl_s,
            limiter=SlidingWindowLimiter(s.adzuna_calls_per_minute, 60),
        )

    # --- low level -------------------------------------------------------------------------
    def get_page(self, country: str, page: int, params: dict) -> dict:
        if not (self.app_id and self.app_key):
            raise AdzunaError("auth", "Adzuna credentials are not configured (ADZUNA_APP_ID/KEY)")
        cache_key = hashlib.sha256(
            json.dumps([country, page, params], sort_keys=True).encode()
        ).hexdigest()
        cached = self.cache.get("adzuna", cache_key, self.cache_ttl_s)
        if cached is not None:
            return cached

        url = f"{self.base_url}/{country}/search/{page}"
        query = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "content-type": "application/json",
            **params,
        }
        last: AdzunaError | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                self.limiter.acquire()
                resp = self.http.get(url, params=query, timeout=self.timeout_s)
            except httpx.TimeoutException:
                last = AdzunaError("timeout", "Adzuna request timed out")
            except httpx.TransportError as exc:
                last = AdzunaError("network", f"network error: {type(exc).__name__}")
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        raise AdzunaError("bad_response", "Adzuna returned non-JSON") from None
                    self.cache.set("adzuna", cache_key, data)
                    return data
                last = self._classify(resp)
            if last.kind not in RETRYABLE or attempt == self.max_attempts:
                raise last
            backoff = min(last.retry_after or 2**attempt, 30)
            self._sleep(backoff)
        raise last or AdzunaError("unknown", "unreachable")

    @staticmethod
    def _classify(resp: httpx.Response) -> AdzunaError:
        code = resp.status_code
        snippet = resp.text[:200].replace("\n", " ")
        if code == 429:
            try:
                retry_after = float(resp.headers.get("Retry-After", ""))
            except ValueError:
                retry_after = None
            return AdzunaError("rate_limited", "Adzuna rate limit hit (429)", retry_after)
        if code in (401, 403):
            return AdzunaError("auth", f"Adzuna rejected the credentials ({code})")
        if code in (400, 404, 422):
            return AdzunaError("bad_request", f"Adzuna rejected the query ({code}): {snippet}")
        if code >= 500:
            return AdzunaError("server", f"Adzuna server error ({code})")
        return AdzunaError("http", f"unexpected HTTP {code}: {snippet}")

    # --- high level ------------------------------------------------------------------------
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
    ) -> SearchResult:
        # title_only matches the words in the job TITLE only. Measured for "data analyst" in
        # Delhi (50 km, 30 days): 17 postings, all analyst roles, versus 47 for a full-text search
        # that also returned data engineers and compliance roles.
        key = "title_only" if title_only else "what"
        params: dict = {key: what, "max_days_old": max_days_old, "results_per_page": PER_PAGE}
        if where:
            params["where"] = where
            if distance_km:
                params["distance"] = distance_km
        pages = min(math.ceil(max_results / PER_PAGE), Thresholds.MAX_PAGES_PER_TOOL_CALL)
        result = SearchResult(what=what)
        for page in range(1, pages + 1):
            try:
                data = self.get_page(country, page, params)
            except AdzunaError as exc:
                result.error = f"{exc.kind}: {exc}"
                break
            result.pages_fetched += 1
            try:
                result.total_available = int(data.get("count") or 0)
            except (TypeError, ValueError):
                result.total_available = None
            rows = data.get("results") or []
            for raw in rows:
                p = Posting.from_adzuna(raw, found_by=what) if isinstance(raw, dict) else None
                if p:
                    result.postings.append(p)
                else:
                    result.malformed += 1
            if len(rows) < PER_PAGE or (result.total_available or 0) <= page * PER_PAGE:
                break
        result.postings = result.postings[:max_results]
        return result


def search_plan(client, plan: SearchPlan, what: str, max_results: int) -> SearchResult:
    """One search in the plan's location and window. If the region-qualified location finds
    nothing, the bare city is tried once, in case the API doesn't know that spelling."""

    def run(where: str | None) -> SearchResult:
        return client.search(
            country=plan.country_code,
            what=what,
            where=where,
            max_days_old=plan.max_days_old,
            distance_km=plan.distance_km,
            max_results=max_results,
            title_only=plan.title_only,
        )

    result = run(plan.query_where)
    if plan.where_qualifier and not result.error and not result.total_available:
        result = run(plan.where)
    return result


class SearchJobsInput(BaseModel):
    what: str = Field(description="One job-title search phrase, e.g. 'data analyst'")
    max_results: int = Field(
        default=100,
        ge=10,
        le=200,
        description="How many postings to fetch for this phrase (fetched 50 per page)",
    )


def make_search_jobs_tool(client: AdzunaClient, plan: SearchPlan) -> BaseTool:
    """Build the tool for one fetch round. Location, country and date window come from the
    approved plan and are not tool arguments: the model chooses WHAT to search and HOW MUCH, and
    cannot drift to a location the user didn't ask for."""

    @tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
    def search_jobs(what: str, max_results: int = 100) -> tuple[str, SearchResult]:
        """Search live job postings (Adzuna) for one job-title phrase in the plan's location and
        date window. Several calls in one turn run in parallel. Returns how many postings were
        found and how many exist in total."""
        result = search_plan(client, plan, what, max_results)
        content = (
            f"search '{what}': fetched {len(result.postings)} postings "
            f"({result.pages_fetched} page(s)); Adzuna reports {result.total_available} total."
        )
        if result.error:
            content += f" ERROR: {result.error}."
        return content, result

    return search_jobs
