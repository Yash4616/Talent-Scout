"""Deterministically computed market statistics and evidence-backed insights.

Nothing in this module is produced by an LLM: these are the numbers the brief is allowed to cite.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from talent_scout.schemas.common import Confidence, Outlook, PayPeriod


class EmployerCount(BaseModel):
    name: str
    postings: int


class DemandStats(BaseModel):
    raw_postings_fetched: int
    relevant_postings: int
    analysed_postings: int
    adzuna_reported_total: int | None = Field(
        description="Largest 'count' Adzuna reported for any single query (before relevance "
        "filtering); None when the sample mixes search scopes and no total describes it"
    )
    window_days: int
    posted_last_7d: int
    posted_8_to_14d: int
    posted_15_to_30d: int
    posted_older: int
    undated: int
    freshness_basis_days: int = Field(
        default=30,
        description="Span the 7-day share is measured over: 30 days, or the search window if "
        "shorter. A wider (broadened) window does not dilute the share with older postings",
    )
    dated_in_basis: int | None = Field(
        default=None,
        description="Dated postings within freshness_basis_days: the base of the 7-day share",
    )
    recent_posting_ids: list[str] = Field(
        default_factory=list, description="Postings from the last 7 days"
    )
    median_age_days: float | None = Field(
        description="Median age of the postings within freshness_basis_days"
    )
    unique_employers: int
    postings_with_employer: int
    top_employers: list[EmployerCount]
    top5_postings: int
    top5_posting_ids: list[str] = Field(
        default_factory=list, description="Postings from the top 5 employers"
    )
    top5_employer_share: float | None
    postings_per_week: float | None = Field(
        description="Relevant postings in the SAMPLE per week; capped by how many were fetched"
    )
    estimated_relevant_total: int | None = Field(
        default=None,
        description="Adzuna's reported total for searches of one scope, scaled by the share of "
        "fetched postings that were relevant: an estimate of the whole market, not a count. "
        "None when the fetched postings come from searches of different scope",
    )
    estimated_per_week: float | None = Field(
        default=None, description="The estimate per week of the window its Adzuna total covers"
    )
    estimate_window_days: int | None = Field(
        default=None, description="Date window of the searches the estimate's total came from"
    )
    market_estimate_note: str | None = Field(
        default=None, description="Why no market-wide estimate is given, when one is omitted"
    )

    @property
    def freshness_base(self) -> int:
        """Denominator of the 7-day share (all dated postings for objects built without it)."""
        if self.dated_in_basis is not None:
            return self.dated_in_basis
        return self.relevant_postings - self.undated

    @property
    def freshness_days(self) -> int:
        """Days the base of the 7-day share spans: freshness_basis_days, or the search window
        for objects built without dated_in_basis (their base is every dated posting)."""
        if self.dated_in_basis is not None or not self.window_days:
            return self.freshness_basis_days
        return self.window_days

    @property
    def freshness_measurable(self) -> bool:
        """A 7-day share says something only over a longer span: over the last 7 days (or
        fewer) every posting is recent, so the share is 100% by construction."""
        return bool(self.freshness_base) and self.freshness_days > 7


class SalaryObservation(BaseModel):
    posting_id: str
    annual_low: float
    annual_high: float
    midpoint: float
    source: Literal["adzuna", "text"]
    period: PayPeriod
    converted: bool


class FxNote(BaseModel):
    from_currency: str
    to_currency: str
    rate: float
    rate_date: str
    source: str


class SalaryStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    analysed_postings: int
    disclosed_postings: int = Field(
        description="Postings with employer-disclosed pay used in stats"
    )
    pay_stated_postings: int = Field(
        default=0,
        description="Postings that state pay at all, including figures later removed as "
        "outliers or unusable; the numerator of disclosure_share",
    )
    disclosure_share: float | None
    predicted_excluded: int = Field(
        description="Adzuna-estimated salaries, excluded as not disclosed"
    )
    unparseable: int
    outliers_removed: int
    converted_from_other_period: int
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    median_ci_low: float | None = None
    median_ci_high: float | None = None
    observations: list[SalaryObservation] = Field(default_factory=list)
    fx: FxNote | None = None


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float
    ci_low: float
    ci_high: float
    variants: list[str] = Field(default_factory=list)
    posting_ids: list[str] = Field(default_factory=list)


class WorkModeStats(BaseModel):
    remote: int = 0
    hybrid: int = 0
    onsite: int = 0
    unknown: int = 0
    flexible_posting_ids: list[str] = Field(default_factory=list)

    @property
    def known(self) -> int:
        return self.remote + self.hybrid + self.onsite


class TitleStat(BaseModel):
    title: str
    postings: int


class MarketStats(BaseModel):
    demand: DemandStats
    salary: SalaryStats
    skills: list[SkillStat]
    work_mode: WorkModeStats
    top_titles: list[TitleStat]
    core_titles: list[TitleStat] = Field(
        default_factory=list,
        description="Titles grouped without level words or team/product qualifiers",
    )
    extraction_coverage: int = Field(description="Relevant postings with a successful extraction")


class Insight(BaseModel):
    """A finding computed from the data, with its evidence and a rule-based confidence."""

    id: str
    dimension: Literal["demand", "compensation", "skills", "work_mode"]
    facts: dict[str, str] = Field(description="Display-ready values the text may cite verbatim")
    default_text: str = Field(description="Deterministic phrasing, used by the template fallback")
    n_postings: int = Field(
        description="The base: postings the finding is measured over (the 242 in '9 of 242')"
    )
    confidence: Confidence
    confidence_reason: str
    supporting_posting_ids: list[str] = Field(
        description="Sample of up to 10 of the supporting postings"
    )
    supporting_total: int = Field(
        description="Postings that show the finding itself (the 9 in '9 of 242'); the brief's "
        "'Supporting postings' column"
    )


class OutlookAssessment(BaseModel):
    """Output of the deterministic outlook rubric (analysis/outlook.py)."""

    label: Outlook
    points: int
    signals: list[str]
    confidence: Confidence
    sufficient_data: bool = True  # False: too few relevant postings for the label to mean much
