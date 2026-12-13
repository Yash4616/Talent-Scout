"""Enums shared across schemas. String enums keep JSON output readable and LLM schemas explicit."""

from __future__ import annotations

from enum import StrEnum


class Seniority(StrEnum):
    INTERN = "intern"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    EXECUTIVE = "executive"


class WorkMode(StrEnum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNKNOWN = "unknown"


class PayPeriod(StrEnum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    UNKNOWN = "unknown"


class Confidence(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Outlook(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


def truncate_to(limit: int):
    """A `mode="before"` validator body: keep the first `limit` items of an LLM-produced list.

    The schema still advertises the limit to the model; this only stops one over-long answer
    (a posting with 26 skills) from invalidating a whole batch and costing a retry."""

    def _cut(value):
        return list(value)[:limit] if isinstance(value, list | tuple) else value

    return _cut


def clamp_to(low: int, high: int):
    """A `mode="before"` validator body: pull an out-of-range number back into range."""

    def _clamp(value):
        try:
            return min(max(int(value), low), high)
        except (TypeError, ValueError):
            return value

    return _clamp
