"""Schemas for the intake and clarification stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from talent_scout.analysis.geo import ADZUNA_COUNTRIES
from talent_scout.schemas.common import Seniority, WorkMode, truncate_to

# Country names and common non-ISO spellings -> the Adzuna country code
_COUNTRY_NAMES = {name.lower(): code for code, (name, _) in ADZUNA_COUNTRIES.items()} | {
    "uk": "gb",
    "great britain": "gb",
    "britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "wales": "gb",
    "northern ireland": "gb",
    "usa": "us",
    "united states of america": "us",
    "america": "us",
}


class HiringRequest(BaseModel):
    """The hiring request as the user stated it. Fields are null unless stated or unambiguous.

    LLM-facing: produced by the intake and incorporate-answers prompts.
    """

    role: str = Field(description="Job role/title as requested, cleaned up but not reinterpreted")
    location_text: str | None = Field(
        default=None, description="Location exactly as the user wrote it, or null if none given"
    )
    city: str | None = Field(default=None, description="City, only if the user named one")
    region: str | None = Field(
        default=None, description="State/province/region, only if named or certain from the city"
    )
    country: str | None = Field(
        default=None,
        description="ISO 3166-1 alpha-2 country code in lowercase (e.g. 'us', 'in', 'gb'), "
        "only if stated or certain from the city/region",
    )
    seniority: Seniority | None = Field(default=None, description="Only if stated")
    work_mode: WorkMode | None = Field(default=None, description="Only if stated")
    currency: str | None = Field(
        default=None, description="ISO 4217 code (e.g. 'USD'), only if the user asked for one"
    )
    extra_details: list[str] = Field(
        default_factory=list, description="Any other stated requirements, verbatim and short"
    )

    @field_validator("currency")
    @classmethod
    def _currency(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().upper()
        return v if len(v) == 3 and v.isalpha() else None

    @field_validator("country")
    @classmethod
    def _country(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = " ".join(v.strip().lower().replace(".", "").split())
        # a model sometimes writes the name ("United Kingdom", "USA") instead of the code;
        # dropping it would make the agent ask which country London is in
        v = _COUNTRY_NAMES.get(v, v)
        return v if len(v) == 2 and v.isalpha() else None

    @field_validator("role")
    @classmethod
    def _role(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("role must not be empty")
        return v


class Ambiguity(BaseModel):
    """One thing that would change the search or the analysis if interpreted differently."""

    field: Literal["role", "location", "seniority", "currency", "other"]
    issue: str = Field(description="What is ambiguous and why it matters for the market brief")
    question: str = Field(description="One short, specific question for the user")
    options: list[str] = Field(
        default_factory=list, max_length=5, description="2-5 likely answers, most likely first"
    )
    default_assumption: str = Field(
        description="What to assume if the user cannot clarify (normally the first option)"
    )

    _cap_options = field_validator("options", mode="before")(truncate_to(5))


class ClarityAssessment(BaseModel):
    """LLM-facing: decides whether the request is specific enough to research."""

    reasoning: str = Field(description="One or two sentences explaining the decision")
    ambiguities: list[Ambiguity] = Field(
        default_factory=list,
        max_length=3,
        description="Empty if the request is clear enough. At most 3, most important first.",
    )

    _cap_ambiguities = field_validator("ambiguities", mode="before")(truncate_to(3))

    @property
    def is_clear(self) -> bool:
        return not self.ambiguities


class ClarifyingQuestion(BaseModel):
    """A question shown to the user during the clarify pause."""

    id: str
    field: str
    question: str
    why: str
    options: list[str] = Field(default_factory=list)
    default_assumption: str = ""


class QAPair(BaseModel):
    round: int
    question_id: str
    question: str
    answer: str
    field: str = Field(
        default="", description="What the question asked about (role, location, ...)"
    )
    assumed: bool = Field(
        default=False, description="True when the answer is a default the agent assumed"
    )


class UserPrefs(BaseModel):
    """Long-term preferences stored in the LangGraph Store, per user, across runs."""

    currency: str | None = None
    review_plan: bool = True


class ResolvedRequest(BaseModel):
    """The request after clarification, mapped onto what the jobs API can query."""

    role: str
    country_code: str = Field(description="Adzuna country endpoint, e.g. 'us', 'in'")
    country_name: str
    where: str | None = Field(description="Adzuna 'where' string; None means whole country")
    location_label: str = Field(description="Human-readable location for the brief")
    region: str | None = None
    city: str | None = None
    distance_km: int | None = Field(default=None, description="Search radius around `where`")
    area_terms: list[str] = Field(
        default_factory=list,
        description="Adzuna area labels; a posting must list at least one to count as local",
    )
    metro: str | None = Field(default=None, description="Cross-state metro searched, if any")
    seniority: Seniority | None = None
    work_mode: WorkMode | None = None
    local_currency: str
    report_currency: str
    currency_source: Literal["user", "saved_preference", "market_default"]
