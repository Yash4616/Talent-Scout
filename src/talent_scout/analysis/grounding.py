"""Grounding validator: every number in LLM-written text must match a computed value.

This is what makes "every number traces back to real postings" checkable rather than hoped for.
Numbers are parsed with their suffixes ('6.5L', '120k', '42%') and compared with tolerance, so the
model may say '42%' for a share of 0.4183 but cannot say '45%'.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(%|percent\b|k\b|lpa\b|lakhs?\b|lacs?\b|l\b|cr\b|crores?\b|m\b|mn\b|million\b|bn\b|billion\b)?",
    re.IGNORECASE,
)
_MULT = {
    "k": 1e3,
    "lpa": 1e5,
    "lakh": 1e5,
    "lakhs": 1e5,
    "lac": 1e5,
    "lacs": 1e5,
    "l": 1e5,
    "cr": 1e7,
    "crore": 1e7,
    "crores": 1e7,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "bn": 1e9,
    "billion": 1e9,
}

# Numbers that carry no claim, recognised by their context rather than their size alone (a bare
# small integer can be an invented count, so it must be grounded like any other number):
# list sizes ("top 3", "3 most requested") and calendar years ("in 2026", not "USD 2,050").
_LIST_BEFORE = re.compile(r"\btop\s*$", re.IGNORECASE)
_LIST_AFTER = re.compile(
    r"^\s*(most|largest|biggest|leading|main|key|top|highest|lowest)\b", re.IGNORECASE
)
_MONEY_BEFORE = re.compile(r"(\b[A-Z]{3}|[$£€₹¥]|\bRs\.?)\s*$")
_YEAR_BEFORE = re.compile(r"\b(in|since|of|by|during|until|from)\s*$", re.IGNORECASE)

# Definitional numbers, allowed only in the context that makes them definitional: the names of
# the statistics ("95% CI", "25th-75th percentile") and the recency bucket ("last 7 days").
# Anywhere else ("95% of postings", "75 employers") they must be grounded like any number.
STRUCTURAL: list[tuple[float, re.Pattern]] = [
    (95, re.compile(r"^\s*(%|percent)?\s*(CI|confidence)", re.IGNORECASE)),
    *[
        (v, re.compile(r"^(th)?\b[\s\-\u2013to\dth]{0,10}percentile", re.IGNORECASE))
        for v in (25, 50, 75)
    ],
    (7, re.compile(r"^\s*days", re.IGNORECASE)),
    # "the middle 50% range" of salaries is the interquartile range, not a share of postings
    (
        50,
        re.compile(
            r"^\s*(%|percent)?\s*(range|band|between|of (disclosed )?(salar|pay))", re.IGNORECASE
        ),
    ),
]


@dataclass(frozen=True)
class FoundNumber:
    value: float
    is_percent: bool
    text: str
    harmless: bool = False  # a list size or a calendar year, judged from the surrounding words
    after: str = ""  # the words that follow, for context-only numbers


def extract_numbers(text: str) -> list[FoundNumber]:
    text = text or ""
    out = []
    for m in _NUMBER.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        value = float(raw.replace(",", ""))
        is_percent = suffix in ("%", "percent")
        if not is_percent and suffix:
            value *= _MULT.get(suffix, 1)
        before, after = text[: m.start()], text[m.end() :]
        list_size = (
            not suffix
            and value.is_integer()
            and 1 <= value <= 10
            and bool(_LIST_BEFORE.search(before) or _LIST_AFTER.match(after))
        )
        year = (
            not suffix
            and raw.isdigit()
            and len(raw) == 4
            and 2000 <= value <= 2100
            and bool(_YEAR_BEFORE.search(before))
            and not _MONEY_BEFORE.search(before)
        )
        out.append(
            FoundNumber(value, is_percent, m.group(0).strip(), list_size or year, after[:30])
        )
    return out


def _close(a: float, b: float, rel: float = 0.01, abs_tol: float = 0.51) -> bool:
    return abs(a - b) <= max(abs_tol, rel * abs(b))


@dataclass
class AllowedNumbers:
    values: set[float]
    percents: set[float]
    contextual: list[tuple[float, re.Pattern]] = field(default_factory=lambda: list(STRUCTURAL))

    def permits(self, n: FoundNumber) -> bool:
        if any(n.value == v and pat.match(n.after) for v, pat in self.contextual):
            return True
        if n.is_percent:
            return any(_close(n.value, p, rel=0, abs_tol=1.01) for p in self.percents)
        if n.harmless:
            return True
        # Counts and amounts are matched against counts and amounts only: a share of 42% does
        # not license "42 postings". 2.5% relative tolerance absorbs rounding such as
        # 652,300 -> '6.5L' or '652k'.
        return any(_close(n.value, v, rel=0.025, abs_tol=0.51) for v in self.values)


def allowed_from(
    numbers: list[float], shares: list[float], fact_strings: list[str]
) -> AllowedNumbers:
    """Build the permitted set from raw stats, shares (0-1) and display-ready fact strings."""
    values = {float(x) for x in numbers if x is not None}
    percents = {round(s * 100, 4) for s in shares if s is not None}
    for s in fact_strings:
        for n in extract_numbers(s):
            (percents if n.is_percent else values).add(n.value)
    return AllowedNumbers(values, percents)


# Shares written as words. A live brief said "roughly a quarter" for a computed 32%: digits were
# checked, words were not. A phrase passes if some computed share is within FRACTION_TOLERANCE
# percentage points of it.
FRACTION_TOLERANCE = 5.0
_FRACTION_WORDS = {
    "half": 50.0,
    "third": 100 / 3,
    "quarter": 25.0,
    "fifth": 20.0,
    "tenth": 10.0,
}
_COUNT_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4}
_IN_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
_FRACTION = re.compile(
    r"\b(a|one|two|three|four)[\s-]+(half|thirds?|quarters?|fifths?|tenths?)\b"
    r"(?![\s-]*(?:day|hour|time|party|parties|year|month|week|of\s+the\s+(?:year|month))\b)"
    r"|\bhalf\s+(?:of\s+)?(?:the\s+|all\s+)?(?:postings|listings|jobs|roles|ads|employers)\b"
    r"|\bone\s+in\s+(two|three|four|five|ten)\b",
    re.IGNORECASE,
)


def verbal_shares(text: str) -> list[tuple[str, float]]:
    """Every share written in words, with the percentage it means."""
    out = []
    for m in _FRACTION.finditer(text):
        count, unit, one_in = m.group(1), m.group(2), m.group(3)
        if one_in:
            pct = 100 / _IN_WORDS[one_in.lower()]
        elif unit:
            pct = _COUNT_WORDS[count.lower()] * _FRACTION_WORDS[unit.lower().rstrip("s")]
        else:
            pct = 50.0
        out.append((m.group(0), pct))
    return out


def ungrounded_numbers(text: str, allowed: AllowedNumbers) -> list[str]:
    bad = [n.text for n in extract_numbers(text) if not allowed.permits(n)]
    bad += [
        phrase
        for phrase, pct in verbal_shares(text)
        if not any(abs(pct - p) <= FRACTION_TOLERANCE for p in allowed.percents)
    ]
    return bad


_CURRENCY_CODE = re.compile(r"\b([A-Z]{3})\s?\d")
KNOWN_CURRENCIES = {
    "USD",
    "GBP",
    "EUR",
    "INR",
    "AUD",
    "CAD",
    "NZD",
    "SGD",
    "ZAR",
    "BRL",
    "PLN",
    "CHF",
    "MXN",
    "JPY",
    "CNY",
    "AED",
    "SEK",
    "NOK",
    "DKK",
}


def wrong_currencies(text: str, currency: str) -> list[str]:
    """Currency codes used with an amount that are not the brief's reporting currency."""
    return sorted(
        {c for c in _CURRENCY_CODE.findall(text or "") if c in KNOWN_CURRENCIES and c != currency}
    )


# abbreviations whose full stop does not end a sentence ("e.g. SQL", "U.S. employers")
_ABBREVIATIONS = re.compile(
    r"\b(e\.g|i\.e|etc|vs|approx|incl|est|no|inc|ltd|co|rs|U\.S|U\.K|U\.A\.E)\.", re.IGNORECASE
)


def sentence_count(text: str) -> int:
    protected = _ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", "\u2024"), text or "")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected.strip())
    return len([p for p in parts if p.strip()])
