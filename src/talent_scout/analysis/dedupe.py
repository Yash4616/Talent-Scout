"""Duplicate and relevance filtering that needs no LLM.

Exact duplicates (same Adzuna id) are already merged by the state reducer. Here we catch
cross-posted copies: same normalised title + employer + location, usually via several job boards.
"""

from __future__ import annotations

import re
from datetime import datetime

from talent_scout.analysis.text import normalize, tokens
from talent_scout.schemas.posting import Posting

_COMPANY_NOISE = re.compile(
    r"\b(inc|llc|ltd|limited|pvt|private|plc|corp|corporation|co|company|gmbh|llp|lp|sa|ag|bv)\b\.?"
)
_TITLE_NOISE = re.compile(r"[\(\[].*?[\)\]]")


# Level and grade words: "Senior Software Engineer II" and "Software Engineer" are one job title
# for the purpose of recommending what to call the role. "staff", "lead" and "principal" are
# left out: they are part of real titles ("Staff Nurse", "Lead Generation Executive").
LEVEL_WORDS = {
    "senior",
    "sr",
    "junior",
    "jr",
    "mid",
    "level",
    "entry",
    "associate",
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "1",
    "2",
    "3",
    "4",
}
# Everything after one of these is usually a team, product, location or contract note:
# "Software Engineer, NetSuite SuiteBilling", "Data Analyst - Payments", "Analyst | Remote".
_QUALIFIER_START = re.compile(r"\s+[-\u2013\u2014|]\s+|[,(\[|:]")


def core_title(title: str) -> str:
    """The job title without its level words or trailing qualifiers, in its original casing."""
    head = _QUALIFIER_START.split(title, maxsplit=1)[0]
    words = [w for w in re.split(r"\s+", head.strip()) if w]
    kept = [w for w in words if re.sub(r"[^\w]", "", w).lower() not in LEVEL_WORDS]
    return " ".join(kept).strip(" -./")


def normalize_company(name: str | None) -> str:
    key = _COMPANY_NOISE.sub(" ", normalize(name or ""))
    return " ".join(re.sub(r"[^\w\s&]", " ", key).split())


def normalize_title(title: str) -> str:
    t = _TITLE_NOISE.sub(" ", normalize(title))
    return " ".join(re.sub(r"[^\w\s+#/]", " ", t).split())


def fingerprint(p: Posting) -> tuple[str, str, str, str]:
    """Cross-posted copies share title, employer, location AND description text. Two different
    openings at one employer (e.g. two teams hiring a Data Analyst) usually differ in the text,
    so they are kept as separate demand."""
    return (
        normalize_title(p.title),
        normalize_company(p.company),
        normalize(p.location_display or ""),
        normalize(p.description)[:150],
    )


def dedupe(postings: list[Posting]) -> tuple[list[Posting], dict[str, str]]:
    """Keep the most recently created copy of each fingerprint.

    Returns (kept, duplicates) where duplicates maps a dropped id to the id kept instead.
    Postings with no employer are never merged (too risky to call them the same job).
    """
    floor = datetime.min.replace(tzinfo=None)

    def created_key(p: Posting):
        return p.created.replace(tzinfo=None) if p.created else floor

    best: dict[tuple, Posting] = {}
    duplicates: dict[str, str] = {}
    for p in sorted(postings, key=created_key, reverse=True):
        fp = fingerprint(p)
        if not fp[1]:
            best[(p.id,)] = p
            continue
        if fp in best:
            duplicates[p.id] = best[fp].id
        else:
            best[fp] = p
    kept_ids = {p.id for p in best.values()}
    return [p for p in postings if p.id in kept_ids], duplicates


def matches_any_variant(title: str, variants: list[str]) -> bool:
    """Deterministic accept: every word of some title variant appears in the posting title.

    'Senior Data Analyst' matches variant 'data analyst'. Titles that don't match aren't
    rejected; they go to the LLM relevance check instead.
    """
    title_toks = tokens(title)
    return any(tokens(v) and tokens(v) <= title_toks for v in variants)


def has_excluded_term(title: str, exclude_terms: list[str]) -> str | None:
    title_toks = tokens(title)
    for term in exclude_terms:
        if tokens(term) and tokens(term) <= title_toks:
            return term
    return None


def location_matches(p: Posting, required_terms: list[str]) -> bool | None:
    """Check Adzuna's location hierarchy (e.g. ['US', 'Texas', 'Travis County', 'Austin']).

    True if the hierarchy lists ANY of the terms: a metro such as Delhi NCR spans several states.
    None means the posting has no hierarchy to check (kept, counted as unverified).
    """
    if not required_terms:
        return True
    if not p.location_area:
        return None
    area = {normalize(a) for a in p.location_area}
    return any(normalize(t) in area for t in required_terms)
