"""The market brief.

Split in two on purpose:
- `BriefNarrative` is the only part an LLM writes (wording and choices among given candidates).
- `MarketBrief` is assembled in code: counts, confidence tags, salary bands and run notes are copied
  from computed values, so the model cannot alter them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from talent_scout.schemas.common import Confidence, Outlook
from talent_scout.schemas.posting import FetchAttempt
from talent_scout.schemas.request import QAPair


class InsightText(BaseModel):
    insight_id: str = Field(description="Id of the insight being phrased, copied exactly")
    text: str = Field(description="One sentence; numbers copied verbatim from that insight's facts")


class BriefNarrative(BaseModel):
    """LLM-facing output of the brief writer."""

    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightText] = Field(description="One entry per given insight, same ids")
    outlook_reason: str = Field(
        description="One line justifying the given outlook from its signals"
    )
    suggested_title: str = Field(description="Exactly one of the given title candidates")
    lead_skills: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="3-6 skills chosen from the given skill candidates; empty if there are none",
    )


class BriefInsight(BaseModel):
    id: str
    dimension: str
    text: str
    confidence: Confidence
    confidence_reason: str
    n_postings: int
    supporting_posting_ids: list[str]
    supporting_total: int


class SalaryBand(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    low: float = Field(description="25th percentile")
    median: float
    high: float = Field(description="75th percentile")
    based_on_postings: int
    confidence: Confidence


class LeadSkill(BaseModel):
    skill: str
    share: float
    postings: int


class Recommendations(BaseModel):
    suggested_title: str
    title_basis: str
    salary_band: SalaryBand | None
    salary_note: str
    lead_skills: list[LeadSkill]
    lead_skills_note: str = Field(
        default="",
        description="What the skill shares are measured over, or why no skill is recommended",
    )


class HiringOutlook(BaseModel):
    label: Outlook = Field(
        description="Demand pressure from the hiring client's side, a demand-side proxy "
        "(postings carry no candidate-supply data): Favourable = little employer competition, "
        "so easier to hire; Competitive = many employers hiring the same people; Hard to fill "
        "= heavy, broad, fresh demand, so the hardest to hire"
    )
    reason: str
    signals: list[str]
    confidence: Confidence
    sufficient_data: bool = Field(
        default=True,
        description="False when fewer than 30 relevant postings were found: the label is "
        "indicative only",
    )


class RunNotes(BaseModel):
    request_text: str
    questions_asked: list[QAPair]
    plan_review: str
    assumptions: list[str]
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    broaden_rounds: int
    enough_postings: bool
    fetch_attempts: list[FetchAttempt]
    warnings: list[str]
    models_used: list[str]
    prompt_version: str
    brief_generation: Literal["llm", "llm_after_retry", "template"]
    data_source: str
    generated_at: datetime
    seconds_by_stage: dict[str, float] = Field(
        default_factory=dict,
        description="Wall-clock seconds per pipeline stage over the whole run, across pauses and restarts (time waiting for a human excluded)",
    )


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[BriefInsight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
