"""Job posting records. Parsing is defensive: every Adzuna field may be missing or oddly typed."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

_TAG = re.compile(r"<[^>]+>")


def _clean_text(value: Any) -> str:
    text = html.unescape(_TAG.sub(" ", str(value or "")))
    return " ".join(text.split())


def _to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _strip_tracking(url: Any) -> str | None:
    """Drop utm_* query parameters: Adzuna puts the API app_id in utm_source, and the links are
    shown to users and saved in samples/. The job page opens the same without them."""
    if not url:
        return None
    parts = urlsplit(str(url))
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def _to_bool_flag(value: Any) -> bool | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"1", "true", "yes"}:
        return True
    if s in {"0", "false", "no"}:
        return False
    return None


def _to_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


class Posting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location_display: str | None = None
    location_area: list[str] = Field(default_factory=list)
    description: str = ""
    created: datetime | None = None
    url: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool | None = None
    contract_time: str | None = None
    contract_type: str | None = None
    category: str | None = None
    found_by: str = Field(default="", description="The search phrase that returned this posting")

    @classmethod
    def from_adzuna(cls, raw: dict[str, Any], found_by: str = "") -> Posting | None:
        """Return None for records too broken to use (no id or no title)."""
        pid = raw.get("id")
        title = _clean_text(raw.get("title"))
        if not pid or not title:
            return None
        company = raw.get("company") or {}
        location = raw.get("location") or {}
        category = raw.get("category") or {}
        area = location.get("area") if isinstance(location, dict) else None
        return cls(
            id=str(pid),
            title=title,
            company=_clean_text(company.get("display_name")) or None
            if isinstance(company, dict)
            else None,
            location_display=_clean_text(location.get("display_name")) or None
            if isinstance(location, dict)
            else None,
            location_area=[str(a) for a in area] if isinstance(area, list) else [],
            description=_clean_text(raw.get("description")),
            created=_to_datetime(raw.get("created")),
            url=_strip_tracking(raw.get("redirect_url")),
            salary_min=_to_float(raw.get("salary_min")),
            salary_max=_to_float(raw.get("salary_max")),
            salary_is_predicted=_to_bool_flag(raw.get("salary_is_predicted")),
            contract_time=raw.get("contract_time"),
            contract_type=raw.get("contract_type"),
            category=category.get("label") if isinstance(category, dict) else None,
            found_by=found_by,
        )


class FetchAttempt(BaseModel):
    """One jobs-API search, kept for the run notes and for debugging."""

    round: int
    # plan: the approved variants, searched at the start of a round; agent: a search the model
    # chose; direct: the fallback when no model could drive the tools
    source: Literal["plan", "agent", "direct"]
    what: str
    where: str | None
    country_code: str
    max_days_old: int
    distance_km: int | None
    title_only: bool = False  # True: matched job titles only; False: full-text search
    pages_fetched: int = 0
    returned: int = 0
    total_available: int | None = None
    error: str | None = None
