"""Search planning, the plan-review pause (HITL #2) and the deterministic broaden ladder."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import ValidationError

from talent_scout.analysis import geo
from talent_scout.analysis.dedupe import matches_any_variant
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import StructuredOutputError
from talent_scout.prompts.search import plan_messages
from talent_scout.schemas.plan import PlanEdit, SearchPlan, SearchPlanDraft
from talent_scout.schemas.request import ResolvedRequest

SENIORITY_WORDS = {
    "intern",
    "junior",
    "senior",
    "lead",
    "principal",
    "staff",
    "head",
    "entry",
    "level",
    "graduate",
    "sr",
    "jr",
    "mid",
}
CLEAR_MESSAGES = [RemoveMessage(id=REMOVE_ALL_MESSAGES)]


def searched_label(plan: SearchPlan, resolved: ResolvedRequest) -> str:
    """Human-readable name of the area a plan actually searches."""
    country = resolved.country_name
    where, km = plan.where, plan.distance_km
    if not where:
        return country
    if where == resolved.city:
        if resolved.metro:
            return f"{where} ({resolved.metro}, within {km or 0} km), {country}"
        base = ", ".join(p for p in (where, resolved.region, country) if p)
        return f"{base} (within {km} km)" if km and km != geo.CITY_RADIUS_KM else base
    if where == resolved.region:
        return f"{where}, {country}"
    return f"{where} (within {km} km), {country}" if km else f"{where}, {country}"


# Words employers use as grades or levels: excluding them would drop real matches
# ("Assistant Manager - Data Analytics", "Data Analytics AVP"), whatever the plan model proposes.
GRADE_WORDS = SENIORITY_WORDS | {
    "assistant",
    "associate",
    "executive",
    "manager",
    "vice",
    "president",
    "avp",
    "vp",
    "director",
    "officer",
    "specialist",
    "consultant",
    "trainee",
    "ii",
    "iii",
}


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9+#]+", text.lower()))


def prune_redundant_variants(variants: list[str], keep_words: set[str] | None = None) -> list[str]:
    """Drop a variant that contains every word of another variant.

    A title search matches all of a phrase's words, so "data analyst" already returns the
    "Data Reporting Analyst" postings: searching the longer phrase spends an API call and a
    page budget for nothing. Variants carrying a word in `keep_words` (the requested seniority)
    are kept, because the relevance gate treats them specially.
    """
    keep_words = keep_words or set()
    sets = [_words(v) for v in variants]
    out = []
    for i, (v, ws) in enumerate(zip(variants, sets, strict=True)):
        redundant = any(j != i and other and other < ws for j, other in enumerate(sets))
        if redundant and not (ws & keep_words):
            continue
        out.append(v)
    return out or variants[:1]


def _safe_excludes(terms: list[str], role: str) -> list[str]:
    """Keep exclude terms that name a different occupation; never a grade word or a word of the
    requested role itself."""
    role_words = set(role.lower().split())
    return [t for t in terms if not (set(t.lower().split()) & (GRADE_WORDS | role_words))]


# Countries where many cities share a name across states ("Springfield", "Portland"), so the
# region is sent with the city. Checked live: "Springfield, Illinois" returns Illinois postings,
# a bare "Springfield" returned Massachusetts ones. Not used elsewhere: "Paris, Île-de-France"
# returned no results at all.
REGION_QUALIFIED_COUNTRIES = {"us", "ca", "au"}


def _base_plan(resolved: ResolvedRequest, draft: SearchPlanDraft | None) -> SearchPlan:
    variants = list(draft.title_variants) if draft else []
    if not resolved.seniority:  # no level asked for: a level word would only narrow the search
        variants = list(dict.fromkeys(_strip_level_words(v) for v in variants))
    role_variant = resolved.role.lower()
    if resolved.seniority and resolved.seniority.value not in role_variant:
        role_variant = f"{resolved.seniority.value} {role_variant}"
    # Guard: the requested role itself must be searched, whatever the LLM proposed.
    if not any(matches_any_variant(v, [resolved.role]) for v in variants):
        variants.insert(0, role_variant)
    keep = {resolved.seniority.value} if resolved.seniority else set()
    variants = prune_redundant_variants(variants, keep)
    plan = SearchPlan(
        title_variants=variants[:5],
        exclude_terms=_safe_excludes(draft.exclude_terms, resolved.role) if draft else [],
        country_code=resolved.country_code,
        where=resolved.where,
        distance_km=resolved.distance_km,
        require_area_terms=list(resolved.area_terms),
        max_days_old=draft.max_days_old if draft else 30,
        target_postings=draft.target_postings if draft else 150,
        rationale=draft.rationale if draft else "Fallback plan: the requested role only.",
    )
    if (
        resolved.country_code in REGION_QUALIFIED_COUNTRIES
        and plan.where
        and plan.where == resolved.city
        and resolved.region
        and resolved.region.lower() != resolved.city.lower()
        and not resolved.metro
    ):
        plan.where_qualifier = resolved.region
    plan.location_label = searched_label(plan, resolved)
    return plan


def plan_search(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    resolved = state["resolved"]
    update: dict[str, Any] = {}
    try:
        res = runtime.context.llm.structured(SearchPlanDraft, plan_messages(resolved))
        draft, update["models_used"] = res.value, [res.model]
    except StructuredOutputError as exc:
        draft = None
        update["warnings"] = [f"Planning LLM unavailable; searching the role title only ({exc})"]
    plan = _base_plan(resolved, draft)
    return {
        **update,
        "plan": plan,
        "tool_calls_this_round": 0,
        "messages": CLEAR_MESSAGES,
        "plan_review": "skipped (plan review turned off)",
    }


# ---- HITL pause #2 ------------------------------------------------------------------------------
def _parse_decision(raw: Any) -> tuple[str, dict]:
    if isinstance(raw, str):
        word = raw.strip().lower()
        if word in ("", "y", "yes", "ok", "approve", "approved", "go"):
            return "approve", {}
        if word in ("n", "no", "cancel", "stop", "abort"):
            return "cancel", {}
        return "invalid", {}
    if isinstance(raw, dict):
        action = str(raw.get("action", "approve")).lower()
        return action, raw.get("changes") or raw.get("plan") or {}
    return "invalid", {}


def review_plan(state: ScoutState) -> dict:
    """Show the plan; resume with "approve", "cancel" or {"action": "edit", "changes": {...}}.
    A rejected edit is stored in `plan_review_error` and the router comes straight back here."""
    plan = state["plan"]
    raw = interrupt(
        {
            "type": "review_plan",
            "plan": plan.model_dump(mode="json"),
            "editable_fields": list(PlanEdit.model_fields),
            "error": state.get("plan_review_error"),
        }
    )
    action, changes = _parse_decision(raw)
    if action == "approve":
        return {"plan_review": "approved as proposed", "plan_review_error": None}
    if action == "cancel":
        return {"cancelled": True, "plan_review": "cancelled by user", "plan_review_error": None}
    if action != "edit":
        return {"plan_review_error": f"Unknown action {raw!r}. Use approve, edit or cancel."}
    try:
        edit = PlanEdit.model_validate(changes)
        fields = edit.model_dump(exclude_unset=True)
        if not fields:
            raise ValueError("no changes given")
        new_plan = SearchPlan.model_validate({**plan.model_dump(), **fields})
    except (ValidationError, ValueError) as exc:
        return {"plan_review_error": f"Edit rejected: {exc}"}
    if "where" in fields and fields["where"] != plan.where:
        # the state filter and region belonged to the old location; they cannot be derived
        # for a typed place
        new_plan.require_area_terms = []
        new_plan.where_qualifier = None
    new_plan.location_label = searched_label(new_plan, state["resolved"])
    summary = ", ".join(f"{k}={v}" for k, v in fields.items())
    return {
        "plan": new_plan,
        "plan_review": f"edited by user ({summary})",
        "plan_review_error": None,
        "assumptions": [f"Search plan edited by user: {summary}"],
    }


# ---- broaden ladder ----------------------------------------------------------------------------
# Words that are only ever a level. "staff", "lead" and "head" are left alone here: they are part
# of real job titles ("staff nurse", "head chef").
LEVEL_ONLY_WORDS = {"junior", "jr", "senior", "sr", "mid", "entry", "level"}


def _strip_level_words(variant: str, also: frozenset[str] = frozenset()) -> str:
    drop = LEVEL_ONLY_WORDS | also
    kept = [w for w in variant.split() if w.lower().strip(".-") not in drop]
    return " ".join(kept) or variant


def broaden_search(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Each level strictly widens the search; the changes are recorded for the brief.

    Level 1: more title synonyms (LLM), full-text instead of title-only search, a longer date
    window, a wider city radius.
    Level 2: drop seniority from titles; widen the location: a city goes to its region when
    known (otherwise the largest radius, since switching a city request to a whole country would
    answer a different question); a region goes to the whole country.
    """
    plan, resolved = state["plan"], state["resolved"]
    level = state.get("broaden_count", 0) + 1
    changes: list[str] = []
    update: dict[str, Any] = {}
    new = plan.model_copy(deep=True)

    if level == 1:
        note = (
            "Broadening: the first search found too few postings. Propose up to 5 variants "
            "including NEW synonyms not in: " + ", ".join(plan.title_variants)
        )
        try:
            res = runtime.context.llm.structured(SearchPlanDraft, plan_messages(resolved, note))
            update["models_used"] = [res.model]
            keep = {resolved.seniority.value} if resolved.seniority else set()
            merged = prune_redundant_variants(
                list(dict.fromkeys([*new.title_variants, *res.value.title_variants])), keep
            )[:8]
            added = [v for v in merged if v.lower() not in {x.lower() for x in new.title_variants}]
            if added:
                new.title_variants = merged
                changes.append(f"added title variants {added}")
        except StructuredOutputError:
            pass
        if new.title_only:
            new.title_only = False
            changes.append("searched job descriptions as well as titles")
        if new.max_days_old < 60:
            new.max_days_old = 60
            changes.append("date window widened to 60 days")
        if new.where and new.distance_km and new.distance_km < 100:
            new.distance_km = min(new.distance_km * 2, 100)
            changes.append(f"search radius widened to {new.distance_km} km")
    else:
        asked = frozenset({resolved.seniority.value}) if resolved.seniority else frozenset()
        stripped = list(dict.fromkeys(_strip_level_words(v, asked) for v in new.title_variants))
        if stripped != new.title_variants:
            new.title_variants = stripped[:8]
            changes.append("seniority removed from search titles")
        if resolved.city and resolved.region and not resolved.metro and new.where == resolved.city:
            new.where, new.distance_km, new.where_qualifier = resolved.region, None, None
            changes.append(f"location widened from {resolved.city} to all of {resolved.region}")
        elif resolved.city and new.where == resolved.city:
            if (new.distance_km or 0) < 100:
                new.distance_km = 100
                changes.append(f"search radius widened to 100 km around {resolved.city}")
        elif new.where:
            new.where, new.distance_km, new.require_area_terms = None, None, []
            new.where_qualifier = None
            changes.append(f"location widened to all of {resolved.country_name}")
        if new.max_days_old < 90:
            new.max_days_old = 90
            changes.append("date window widened to 90 days")

    if not changes:  # nothing left to widen: say so rather than pretend
        changes.append("no further way to widen the search; re-fetching")
    new.broaden_level = level
    new.location_label = searched_label(new, resolved)
    return {
        **update,
        "plan": new,
        "broaden_count": level,
        "tool_calls_this_round": 0,
        "llm_fetch_failed": False,
        "messages": CLEAR_MESSAGES,
        "assumptions": [f"Broadened search (round {level}): " + "; ".join(changes) + "."],
    }
