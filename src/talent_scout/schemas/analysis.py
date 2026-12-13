"""LLM-facing extraction schemas. Every extracted fact carries a verbatim evidence quote, which is
checked against the posting text before it is used."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from talent_scout.schemas.common import PayPeriod, Seniority, WorkMode, truncate_to


class SkillMention(BaseModel):
    name: str = Field(description="Skill/tool/technology name, short (e.g. 'SQL', 'Power BI')")
    evidence: str = Field(description="Exact words copied from the posting that mention it")


class PostingExtraction(BaseModel):
    posting_id: str = Field(description="The id given for this posting, copied exactly")
    skills: list[SkillMention] = Field(
        default_factory=list,
        max_length=25,
        description="Concrete skills/tools/certifications the posting asks for. Not soft "
        "traits like 'team player' unless phrased as a skill. Empty if none mentioned.",
    )
    work_mode: WorkMode = Field(default=WorkMode.UNKNOWN, description="Only if stated")
    work_mode_evidence: str | None = Field(default=None, description="Exact words, or null")

    _cap_skills = field_validator("skills", mode="before")(truncate_to(25))
    seniority: Seniority | None = Field(default=None, description="Only if stated or explicit")
    salary_text: str | None = Field(
        default=None,
        description="Pay amount copied exactly from the text (e.g. '₹8-12 LPA'), or null",
    )
    salary_period: PayPeriod = Field(
        default=PayPeriod.UNKNOWN, description="Period of salary_text if stated"
    )


class BatchExtraction(BaseModel):
    items: list[PostingExtraction] = Field(description="One item per posting, same ids as given")


class TitleJudgement(BaseModel):
    index: int = Field(description="The index number given for the title")
    title: str = Field(
        default="",
        description="The title text exactly as given, so the verdict can be matched to it",
    )
    relevant: bool = Field(description="True if this job is the requested role (any seniority)")
    reason: str = Field(description="A few words of justification")


class TitleRelevanceBatch(BaseModel):
    judgements: list[TitleJudgement]


class SkillMapping(BaseModel):
    raw: str = Field(description="The skill string exactly as given")
    canonical: str = Field(description="Canonical name; identical to raw if already canonical")


class SkillCanonicalMap(BaseModel):
    mappings: list[SkillMapping]
