"""Search plan schemas. The LLM drafts only the creative parts; location is filled from the resolved
request so it cannot be hallucinated."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
    rationale: str = ""
    location_label: str = Field(
        default="",
        description="The area actually searched, for the brief; kept in step with `where` and "
        "`distance_km` when the user edits the plan or the search is broadened",
    )
    broaden_level: int = 0

    @field_validator("title_variants", "exclude_terms")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return _clean_terms(v)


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
