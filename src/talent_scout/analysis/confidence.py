"""Confidence tags derived from sample size and statistical uncertainty, never from the LLM.

- High: strong, consistent evidence across many postings; safe to share.
- Medium: partial or mixed evidence; share with a caveat.
- Low: thin evidence; directional only.
Thresholds live in config.Thresholds and are explained in the README.
"""

from __future__ import annotations

from talent_scout.analysis.statsmath import wilson_interval
from talent_scout.config import Thresholds as T
from talent_scout.schemas.common import Confidence
from talent_scout.schemas.stats import SalaryStats


def proportion_confidence(
    k: int, n: int, min_k_high: int = 0, min_k_medium: int = 0
) -> tuple[Confidence, str]:
    """`min_k_*` add a floor on the count itself, for shares that are claims about a thing being
    asked for (skills): a narrow interval around 2 mentions is still only 2 mentions."""
    if n <= 0:
        return Confidence.LOW, "no postings to measure"
    lo, hi = wilson_interval(k, n)
    half = (hi - lo) / 2
    basis = f"{k} of {n} postings; 95% CI {lo:.0%}-{hi:.0%}"
    if n >= T.PROP_HIGH_MIN_N and half <= T.PROP_HIGH_MAX_HALFWIDTH and k >= min_k_high:
        return Confidence.HIGH, basis
    if n >= T.PROP_MED_MIN_N and half <= T.PROP_MED_MAX_HALFWIDTH and k >= min_k_medium:
        return Confidence.MEDIUM, basis
    if k < min_k_medium:
        return Confidence.LOW, basis + " (few mentions)"
    return Confidence.LOW, basis + " (wide interval or small sample)"


def salary_confidence(s: SalaryStats) -> tuple[Confidence, str]:
    k = s.disclosed_postings
    if k == 0 or s.median is None:
        return Confidence.LOW, "no disclosed salaries"
    rel = ((s.median_ci_high - s.median_ci_low) / 2) / s.median if s.median else 1.0
    basis = f"{k} disclosed salaries; median 95% CI within ±{rel:.0%}"
    if k >= T.SAL_HIGH_MIN_K and rel <= T.SAL_HIGH_MAX_REL_HALFWIDTH:
        level = Confidence.HIGH
    elif k >= T.SAL_MED_MIN_K and rel <= T.SAL_MED_MAX_REL_HALFWIDTH:
        level = Confidence.MEDIUM
    else:
        return Confidence.LOW, basis + " (few or widely spread salaries)"
    converted_share = s.converted_from_other_period / k
    if level is Confidence.HIGH and converted_share > T.SAL_CONVERTED_CAP_SHARE:
        return (
            Confidence.MEDIUM,
            basis + f"; {converted_share:.0%} converted from hourly/monthly pay",
        )
    return level, basis


def demand_confidence(relevant: int, enough: bool, broaden_rounds: int) -> tuple[Confidence, str]:
    """Posting counts are exact for the sample, but the sample is one job board's index."""
    if not enough:
        return Confidence.LOW, (
            f"only {relevant} relevant postings after {broaden_rounds} broadened searches"
        )
    if broaden_rounds == 0:
        return Confidence.HIGH, f"{relevant} relevant postings found without broadening the search"
    return Confidence.MEDIUM, f"{relevant} relevant postings, but only after broadening the search"
