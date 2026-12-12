"""Grounding validator: every number in LLM-written text must match a computed value.

This is what makes "every number traces back to real postings" checkable rather than hoped for.
Numbers are parsed with their suffixes ('6.5L', '120k', '42%') and compared with tolerance, so the
model may say '42%' for a share of 0.4183 but cannot say '45%'.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

# Numbers that carry no claim: list counts ('top 3'), the 2-3 sentence brief format, years.
_HARMLESS_INTS = set(range(0, 11))


@dataclass(frozen=True)
class FoundNumber:
    value: float
    is_percent: bool
    text: str


def extract_numbers(text: str) -> list[FoundNumber]:
    out = []
    for m in _NUMBER.finditer(text or ""):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        value = float(raw.replace(",", ""))
        is_percent = suffix in ("%", "percent")
        if not is_percent and suffix:
            value *= _MULT.get(suffix, 1)
        out.append(FoundNumber(value, is_percent, m.group(0).strip()))
    return out


def _close(a: float, b: float, rel: float = 0.01, abs_tol: float = 0.51) -> bool:
    return abs(a - b) <= max(abs_tol, rel * abs(b))


@dataclass
class AllowedNumbers:
    values: set[float]
    percents: set[float]

    def permits(self, n: FoundNumber) -> bool:
        if n.is_percent:
            return any(_close(n.value, p, rel=0, abs_tol=1.01) for p in self.percents)
        if n.value in _HARMLESS_INTS or (1990 <= n.value <= 2100 and n.value.is_integer()):
            return True
        # 2.5% relative tolerance absorbs rounding such as 652,300 -> '6.5L' or '652k'
        pool = self.values | self.percents
        return any(_close(n.value, v, rel=0.025, abs_tol=0.51) for v in pool)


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


def ungrounded_numbers(text: str, allowed: AllowedNumbers) -> list[str]:
    return [n.text for n in extract_numbers(text) if not allowed.permits(n)]


def sentence_count(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", (text or "").strip())
    return len([p for p in parts if p.strip()])
