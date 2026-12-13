"""Salary normalisation: everything converted to one currency and an annual period.

Rules, in order:
1. Adzuna's structured salary is used only when it is NOT flagged `salary_is_predicted`. A
   predicted value is Adzuna's own estimate, not pay the employer disclosed.
2. Otherwise, a pay figure quoted in the posting text (extracted by the LLM, verified verbatim,
   then parsed here in code) is used.
3. The pay period comes from the text when stated, else from magnitude (see `infer_period`), and
   is converted to annual: hour x2080, day x260, week x52, month x12. Each conversion is counted.
4. Annualised values outside a plausibility band for the currency are rejected as unparseable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from talent_scout.analysis.statsmath import bootstrap_median_ci, quartiles, tukey_fences
from talent_scout.config import Thresholds
from talent_scout.schemas.analysis import PostingExtraction
from talent_scout.schemas.common import PayPeriod
from talent_scout.schemas.posting import Posting
from talent_scout.schemas.stats import SalaryObservation, SalaryStats

ANNUALISE = {
    PayPeriod.HOUR: 2080,
    PayPeriod.DAY: 260,
    PayPeriod.WEEK: 52,
    PayPeriod.MONTH: 12,
    PayPeriod.YEAR: 1,
}

# PROVISIONAL: lowest plausible full-time annual salary per currency. Used to infer the pay period
# from magnitude and to reject garbage. Deliberately low so real salaries are never rejected.
ANNUAL_FLOOR = {
    "USD": 15_000,
    "CAD": 20_000,
    "AUD": 25_000,
    "NZD": 25_000,
    "GBP": 10_000,
    "EUR": 10_000,
    "CHF": 30_000,
    "INR": 100_000,
    "SGD": 15_000,
    "ZAR": 40_000,
    "BRL": 15_000,
    "MXN": 50_000,
    "PLN": 30_000,
}
ANNUAL_CEILING_MULTIPLE = 100  # floor x100 (e.g. USD 1.5M) is treated as an outlier ceiling
HOURLY_AMBIGUOUS_MULTIPLE = (
    20  # hourly guess above floor x20 a year (USD ~144/h): likely a day rate
)
RANGE_MAX_RATIO = 5  # a quoted range whose ends differ more than this is not trusted


def infer_period(value: float, currency: str) -> PayPeriod:
    """Guess the pay period from magnitude relative to the currency's annual floor.

    value >= floor -> annual; value x12 >= floor -> monthly; value x2080 >= floor -> hourly.
    A value that would be a very high hourly rate (over HOURLY_AMBIGUOUS_MULTIPLE x the floor a
    year, e.g. GBP 400) is more likely a contractor DAY rate; it is left unknown (and dropped)
    rather than guessed. Known failure: a low part-time annual salary can look monthly, and a
    weekly figure can look monthly. Text-stated periods win over all of this.
    """
    floor = ANNUAL_FLOOR.get(currency, 10_000)
    if value >= floor:
        return PayPeriod.YEAR
    if value * 12 >= floor:
        return PayPeriod.MONTH
    if value * 2080 >= floor * HOURLY_AMBIGUOUS_MULTIPLE:
        return PayPeriod.UNKNOWN
    if value * 2080 >= floor:
        return PayPeriod.HOUR
    return PayPeriod.UNKNOWN


@dataclass(frozen=True)
class ParsedPay:
    low: float
    high: float
    period: PayPeriod


# Thousands may be grouped with commas (50,000; Indian 6,00,000), spaces or apostrophes
# (45 000 zł, CHF 120'000) or, in continental Europe and Brazil, dots (€50.000).
_NUM = re.compile(
    r"(?<![:\d])(?<!\d[.,])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d{1,3}(?:[ \u00a0\u202f']\d{3})+"
    r"|\d{1,3}(?:\.\d{3})+(?![\d,])|\d+(?:\.\d+)?)\s*"
    r"(k\b|lpa\b|lakhs?\b|lacs?\b|l\b|cr\b|crores?\b|million\b|mn\b)?",
    re.IGNORECASE,
)
DOT_THOUSANDS = {"EUR", "PLN", "BRL", "CHF", "ZAR"}  # "50.000" is fifty thousand there
# "3-5 years", "2 to 4 yrs": the first number is experience, not pay
_EXPERIENCE_RANGE_AFTER = re.compile(
    r"\s*(-|\u2013|to)\s*\d+\s*\+?\s*(years?|yrs?)\b", re.IGNORECASE
)
_SYMBOLS = [
    (re.compile(r"₹|\bRs\.?|\bINR\b", re.I), {"INR"}),
    (re.compile(r"£|\bGBP\b", re.I), {"GBP"}),
    (re.compile(r"€|\bEUR\b", re.I), {"EUR"}),
    (re.compile(r"\$|\bUSD\b"), {"USD", "AUD", "CAD", "NZD", "SGD", "MXN"}),
    (re.compile(r"\bR\$|\bBRL\b"), {"BRL"}),
    (re.compile(r"zł|\bPLN\b", re.I), {"PLN"}),
    (re.compile(r"\bCHF\b"), {"CHF"}),
]


def stated_currencies(text: str) -> set[str]:
    """Currencies a pay text names explicitly ("$" could be any dollar currency)."""
    out: set[str] = set()
    for pattern, codes in _SYMBOLS:
        if pattern.search(text):
            out |= codes
    return out


# numbers that are not pay: "15% bonus", "40 hours/week", "401(k)", "3 years", "5 days"
_NOT_PAY_AFTER = re.compile(
    r"\s*(%|percent|\(k\)|hours?\b|hrs?\b(?!\s*\))|days?\b|weeks?\b|months?\b|years?\b|yrs?\b"
    r"|employees|people|\+\s*years)",
    re.IGNORECASE,
)
# a clock time ("9 pm", "9:30"); "50,000 pm" is Indian shorthand for per month, so only 1-12
_CLOCK_AFTER = re.compile(r"\s*([ap]\.?m\.?\b|:\d\d)", re.IGNORECASE)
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
    "million": 1e6,
    "mn": 1e6,
}
_PERIODS = [
    (
        re.compile(
            r"\b(per\s+hour|an\s+hour|hourly|pro\s+stunde|stündlich|de\s+l.heure|por\s+hora|/\s*h(ou)?r\b|p\.?h\.?\b)",
            re.I,
        ),
        PayPeriod.HOUR,
    ),
    (re.compile(r"\b(per\s+day|daily|/\s*day\b|a\s+day)", re.I), PayPeriod.DAY),
    (re.compile(r"\b(per\s+week|weekly|/\s*w(ee)?k\b)", re.I), PayPeriod.WEEK),
    (
        re.compile(
            r"\b(per\s+month|monthly|monatlich|pro\s+monat|par\s+mois|mensuel|al\s+mes|mensual|miesięcznie|/\s*mo(nth)?\b|p\.?m\.?\b(?!\s*(ist|est|gmt)))",
            re.I,
        ),
        PayPeriod.MONTH,
    ),
    (
        re.compile(
            r"\b(per\s+(year|annum)|annual(ly)?|yearly|jährlich|pro\s+jahr|par\s+an\b|annuel|al\s+año|anual|rocznie|/\s*y(ea)?r\b|p\.?a\.?\b|lpa\b|ctc)",
            re.I,
        ),
        PayPeriod.YEAR,
    ),
]


def _number(raw: str, currency: str | None) -> float:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
        # "50.000": thousands in continental formats; elsewhere read it as a decimal (50.0)
        return float(raw.replace(".", "")) if currency in DOT_THOUSANDS else float(raw)
    return float(re.sub(r"[,\s\u00a0\u202f']", "", raw))


def _closest_period(text: str, anchor: int) -> PayPeriod:
    """The period phrase nearest the pay figure wins ("₹6,00,000 per annum, shift 2 pm to
    11 pm" is yearly; "$100,000 per year, 40 hours per week" is yearly)."""
    best, best_dist = PayPeriod.UNKNOWN, None
    for pattern, period in _PERIODS:
        for m in pattern.finditer(text):
            before = text[max(0, m.start() - 4) : m.start()]
            if period is PayPeriod.MONTH and re.search(r"\b([1-9]|1[0-2])\s*$", before):
                continue  # "2 pm" is a clock time
            dist = abs(m.start() - anchor)
            if best_dist is None or dist < best_dist:
                best, best_dist = period, dist
    return best


def parse_salary_text(text: str, currency: str | None = None) -> ParsedPay | None:
    """Parse a quoted pay figure such as '₹8-12 LPA', '$45/hr', '£30,000 - £35,000', '$120k'.

    Returns None when no usable number is present. A shared suffix applies to a bare number on
    the other end of a range only when it is a short figure ('8-12 LPA' -> 8 LPA to 12 LPA; but
    '$90,000 - 110K' keeps 90,000 as is). Numbers that are clearly not pay ('15% bonus',
    '40 hours/week', '401(k)') are skipped, and a range whose ends differ more than
    RANGE_MAX_RATIO times is rejected rather than trusted.
    """
    if not text:
        return None
    named = stated_currencies(text)
    if currency and named and currency not in named:
        return None  # pay quoted in another currency ("$120k" on an Indian posting)
    found, anchor = [], 0
    for m in _NUM.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        if not suffix and _NOT_PAY_AFTER.match(text, m.end(1)):
            continue
        if _EXPERIENCE_RANGE_AFTER.match(text, m.end(1)):
            continue
        try:
            value = _number(raw, currency)
        except ValueError:
            continue
        if not suffix and value <= 12 and _CLOCK_AFTER.match(text, m.end(1)):
            continue
        found.append((value, suffix))
        anchor = m.end()
        if len(found) == 2:
            break
    if not found:
        return None
    shared = next((s for _, s in reversed(found) if s), "")
    values = [v * _MULT.get(s or (shared if v < 1000 else ""), 1) for v, s in found]
    if any(v <= 0 for v in values):
        return None
    if max(values) / min(values) > RANGE_MAX_RATIO:
        return None
    period = _closest_period(text, anchor)
    if shared == "lpa":
        period = PayPeriod.YEAR
    return ParsedPay(low=min(values), high=max(values), period=period)


@dataclass
class SalaryOutcome:
    observation: SalaryObservation | None
    predicted_excluded: bool = False
    unparseable: bool = False


def observe(posting: Posting, extraction: PostingExtraction | None, currency: str) -> SalaryOutcome:
    """Turn one posting into at most one annualised salary observation."""
    predicted = posting.salary_is_predicted is True
    has_structured = posting.salary_min is not None or posting.salary_max is not None

    low = high = None
    source = "adzuna"
    stated_period = PayPeriod.UNKNOWN
    if has_structured and not predicted:
        low = posting.salary_min or posting.salary_max
        high = posting.salary_max or posting.salary_min
    elif extraction and extraction.salary_text:
        parsed = parse_salary_text(extraction.salary_text, currency)
        if parsed:
            low, high, source = parsed.low, parsed.high, "text"
            stated_period = parsed.period
            if stated_period is PayPeriod.UNKNOWN:
                stated_period = extraction.salary_period
        else:
            return SalaryOutcome(None, predicted_excluded=predicted, unparseable=True)
    else:
        return SalaryOutcome(None, predicted_excluded=predicted)

    assert low is not None and high is not None
    mid = (low + high) / 2
    period = (
        stated_period if stated_period is not PayPeriod.UNKNOWN else infer_period(mid, currency)
    )
    if period is PayPeriod.UNKNOWN:
        return SalaryOutcome(None, predicted_excluded=predicted, unparseable=True)
    factor = ANNUALISE[period]
    a_low, a_high = low * factor, high * factor
    floor = ANNUAL_FLOOR.get(currency, 10_000)
    if not (floor <= (a_low + a_high) / 2 <= floor * ANNUAL_CEILING_MULTIPLE):
        return SalaryOutcome(None, predicted_excluded=predicted, unparseable=True)
    return SalaryOutcome(
        SalaryObservation(
            posting_id=posting.id,
            annual_low=a_low,
            annual_high=a_high,
            midpoint=(a_low + a_high) / 2,
            source=source,  # type: ignore[arg-type]
            period=period,
            converted=period is not PayPeriod.YEAR,
        ),
        # pay came from the posting text, so the job-board estimate was replaced, not excluded
        predicted_excluded=False,
    )


def summarise(
    outcomes: list[SalaryOutcome], analysed: int, currency: str, fx_rate: float = 1.0
) -> SalaryStats:
    """Median, P25-P75 and a bootstrap CI over posting midpoints, after Tukey outlier fences."""
    observations = [o.observation for o in outcomes if o.observation]
    if fx_rate != 1.0:
        observations = [
            o.model_copy(
                update={
                    "annual_low": o.annual_low * fx_rate,
                    "annual_high": o.annual_high * fx_rate,
                    "midpoint": o.midpoint * fx_rate,
                }
            )
            for o in observations
        ]
    # Disclosure counts every posting that states pay, before outliers or unusable figures are
    # removed from the pay statistics: an outlier was still disclosed.
    disclosed_any = len(observations) + sum(o.unparseable for o in outcomes)
    outliers = 0
    if len(observations) >= Thresholds.SAL_OUTLIER_MIN_K:
        lo, hi = tukey_fences([o.midpoint for o in observations])
        kept = [o for o in observations if lo <= o.midpoint <= hi]
        outliers = len(observations) - len(kept)
        observations = kept

    stats = SalaryStats(
        currency=currency,
        analysed_postings=analysed,
        disclosed_postings=len(observations),
        pay_stated_postings=min(disclosed_any, analysed),
        disclosure_share=(min(disclosed_any, analysed) / analysed) if analysed else None,
        predicted_excluded=sum(o.predicted_excluded for o in outcomes),
        unparseable=sum(o.unparseable for o in outcomes),
        outliers_removed=outliers,
        converted_from_other_period=sum(o.converted for o in observations),
        observations=observations,
    )
    if observations:
        mids = [o.midpoint for o in observations]
        p25, median, p75 = quartiles(mids)
        ci_low, ci_high = bootstrap_median_ci(mids)
        stats = stats.model_copy(
            update={
                "p25": p25,
                "median": median,
                "p75": p75,
                "median_ci_low": ci_low,
                "median_ci_high": ci_high,
            }
        )
    return stats
