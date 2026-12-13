"""Search plan schemas. The LLM drafts only the creative parts; location is filled from the resolved
request so it cannot be hallucinated."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from talent_scout.schemas.common import clamp_to, truncate_to


def _clean_terms(values: list[str]) -> list[str]:
    seen, out = set(), []
    for v in values:
        v = " ".join(str(v).split())
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out


class SearchPlanDraft(BaseModel):
    """LLM-facing: the parts of the plan that need judgement."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="1-5 job-title search phrases, the exact requested role first, "
        "then common synonyms employers actually use. No locations in titles.",
    )
    exclude_terms: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Words that mark clearly different roles (e.g. 'civil' when the role is "
        "software engineer). Empty if none.",
    )
    max_days_old: int = Field(default=30, ge=7, le=90, description="Posting age window in days")
    target_postings: int = Field(
        default=150, ge=30, le=400, description="How many relevant postings to aim for"
    )
    rationale: str = Field(description="One sentence on why these variants")

    _cap_lists = field_validator("title_variants", "exclude_terms", mode="before")(truncate_to(5))
    _clamp_days = field_validator("max_days_old", mode="before")(clamp_to(7, 90))
    _clamp_target = field_validator("target_postings", mode="before")(clamp_to(30, 400))

    @field_validator("title_variants", "exclude_terms")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return _clean_terms(v)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=8)
    exclude_terms: list[str] = Field(default_factory=list)
    country_code: str
    where: str | None
    distance_km: int | None = Field(default=None, ge=5, le=250)
    require_area_terms: list[str] = Field(
        default_factory=list,
        description="Adzuna area labels; a posting must list at least one of them to count",
    )
    max_days_old: int = Field(default=30, ge=1, le=120)
    target_postings: int = Field(default=150, ge=10, le=400)
    title_only: bool = Field(
        default=True,
        description="Match the variants against job titles only (precise). The first broaden "
        "switches to full-text search, which finds other title wordings but more noise.",
    )
    rationale: str = ""
    location_label: str = Field(
        default="",
        description="The area actually searched, for the brief; kept in step with `where` and "
        "`distance_km` when the user edits the plan or the search is broadened",
    )
    where_qualifier: str | None = Field(
        default=None,
        description="Region sent with a city so the jobs API finds the right one: a bare "
        "'Springfield' returned Massachusetts postings, 'Springfield, Illinois' Illinois ones",
    )
    broaden_level: int = 0

    @field_validator("title_variants", "exclude_terms")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return _clean_terms(v)

    @model_validator(mode="after")
    def _has_variants(self) -> SearchPlan:
        if not self.title_variants:  # blank lines are cleaned away after the length check
            raise ValueError("at least one non-blank title variant is required")
        return self

    @property
    def query_where(self) -> str | None:
        """The location string sent to the jobs API."""
        if self.where and self.where_qualifier:
            return f"{self.where}, {self.where_qualifier}"
        return self.where


class PlanEdit(BaseModel):
    """What a user may change at the plan-review pause. Unset fields keep their value.
    Unknown keys are rejected so a typo ("max_day_old") is reported, not silently ignored."""

    model_config = ConfigDict(extra="forbid")

    title_variants: list[str] | None = Field(default=None, min_length=1, max_length=8)
    exclude_terms: list[str] | None = None
    where: str | None = None
    distance_km: int | None = Field(default=None, ge=5, le=250)
    max_days_old: int | None = Field(default=None, ge=1, le=120)
    target_postings: int | None = Field(default=None, ge=10, le=400)
    title_only: bool | None = None
