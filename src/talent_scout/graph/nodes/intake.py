"""Long-term memory, intake, the clarify pause (HITL #1) and request resolution."""

from __future__ import annotations

import re
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from talent_scout.analysis import geo
from talent_scout.analysis.text import tokens
from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import StructuredOutputError
from talent_scout.prompts.request import clarity_messages, incorporate_messages, intake_messages
from talent_scout.schemas.common import Seniority, WorkMode
from talent_scout.schemas.request import (
    Ambiguity,
    ClarifyingQuestion,
    ClarityAssessment,
    HiringRequest,
    QAPair,
    ResolvedRequest,
    UserPrefs,
)

PREFS_NAMESPACE = "users"
PREFS_KEY = "prefs"
# The clarify prompt is told not to ask about these; code enforces it.
NEVER_ASK = {"seniority", "currency"}


# Words that show the user actually stated a seniority or work mode. The LLM is told to set
# these fields "only if stated", but in a live run it turned "Software engineer" into
# seniority "mid", which then dropped every Senior posting. Code has the last word.
SENIORITY_EVIDENCE: dict[Seniority, set[str]] = {
    Seniority.INTERN: {"intern", "internship", "trainee", "apprentice", "apprenticeship"},
    Seniority.JUNIOR: {"junior", "jr", "entry", "graduate", "grad", "fresher", "beginner"},
    Seniority.MID: {"mid", "midlevel", "intermediate"},
    Seniority.SENIOR: {"senior", "sr", "experienced"},
    Seniority.LEAD: {"lead", "principal", "staff"},
    Seniority.EXECUTIVE: {"head", "director", "vp", "chief", "executive", "cxo"},
}
WORK_MODE_EVIDENCE: dict[WorkMode, set[str]] = {
    WorkMode.REMOTE: {"remote", "wfh", "anywhere"},
    WorkMode.HYBRID: {"hybrid"},
    WorkMode.ONSITE: {"onsite", "office", "in-office", "site"},
}


def keep_stated_fields(req: HiringRequest, user_text: str) -> tuple[HiringRequest, list[str]]:
    """Clear a seniority or work mode the user's own words do not support, and say so."""
    words = tokens(user_text.replace("-", " ")) | tokens(user_text.replace("-", ""))
    notes, changes = [], {}
    if req.seniority and not (SENIORITY_EVIDENCE.get(req.seniority, set()) & words):
        notes.append(
            f"Ignored seniority '{req.seniority.value}': the request and answers do not state "
            "one, so all levels are included."
        )
        changes["seniority"] = None
    mode = req.work_mode
    if mode and mode != WorkMode.UNKNOWN and not (WORK_MODE_EVIDENCE.get(mode, set()) & words):
        notes.append(f"Ignored work mode '{mode.value}': the request and answers do not state one.")
        changes["work_mode"] = None
    return (req.model_copy(update=changes) if changes else req), notes


def _user_text(raw: str, qa: list[QAPair]) -> str:
    return " ".join([raw, *(q.answer for q in qa)])


# ---- long-term memory -------------------------------------------------------------------------
def load_prefs(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    prefs = UserPrefs()
    if runtime.store is not None:
        item = runtime.store.get((PREFS_NAMESPACE, state.get("user_id") or "anonymous"), PREFS_KEY)
        if item is not None:
            prefs = UserPrefs.model_validate(item.value)
    override = runtime.context.review_plan
    return {
        "prefs": prefs,
        "review_plan_enabled": prefs.review_plan if override is None else override,
        "clarify_rounds": 0,
        "broaden_count": 0,
        "brief_attempts": 0,
        "tool_calls_this_round": 0,
    }


def save_prefs(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Remember only what the user explicitly chose (currency, plan-review toggle)."""
    old = state.get("prefs") or UserPrefs()
    request = state.get("request")
    review = runtime.context.review_plan
    new = UserPrefs(
        currency=(request.currency if request and request.currency else old.currency),
        review_plan=old.review_plan if review is None else review,
    )
    if runtime.store is not None and new != old:
        runtime.store.put(
            (PREFS_NAMESPACE, state.get("user_id") or "anonymous"), PREFS_KEY, new.model_dump()
        )
    return {"prefs": new}


# ---- intake -------------------------------------------------------------------------------------
def fallback_parse(raw: str) -> HiringRequest:
    """Used only when no LLM is reachable: 'Role, Location' split on the first comma."""
    role, _, loc = raw.partition(",")
    loc = loc.strip() or None
    region = loc if loc and loc.lower() in geo.US_STATES else None
    return HiringRequest(
        role=role.strip() or raw.strip(),
        location_text=loc,
        region=region,
        country="us" if region else None,
        city=None if region else loc,
    )


def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    raw = (state.get("raw_request") or "").strip()
    if not raw:
        raw = "(empty request)"
    try:
        res = runtime.context.llm.structured(HiringRequest, intake_messages(raw))
        request, notes = keep_stated_fields(res.value, raw)
        return {"request": request, "models_used": [res.model], "assumptions": notes}
    except StructuredOutputError as exc:
        return {
            "request": fallback_parse(raw),
            "warnings": [f"Intake LLM unavailable, used a simple comma parse ({exc})"],
        }


# ---- clarity decision ---------------------------------------------------------------------------
def deterministic_ambiguities(req: HiringRequest) -> list[Ambiguity]:
    """Rules that must hold regardless of what the LLM says."""
    out = []
    if req.country and not geo.is_supported_country(req.country):
        out.append(
            Ambiguity(
                field="location",
                issue=f"The jobs data source does not cover country '{req.country}'.",
                question="The data source doesn't cover that country. Which supported country "
                "(and city, if any) should I research instead?",
                options=["United States", "United Kingdom", "India", "Canada", "Australia"],
                default_assumption="",  # no safe default: the run stops rather than guess
            )
        )
    if (req.location_text or req.city or req.region) and not req.country:
        # Without a country there is no jobs endpoint to query; asking beats aborting later.
        place = req.city or req.region or req.location_text
        out.append(
            Ambiguity(
                field="location",
                issue=f"Could not tell which country '{place}' is in.",
                question=f"Which country is {place} in?",
                options=["United States", "United Kingdom", "India", "Canada", "Australia"],
                default_assumption="",  # no safe default: the run stops rather than guess
            )
        )
    if not (req.location_text or req.city or req.region or req.country):
        out.append(
            Ambiguity(
                field="location",
                issue="No location given.",
                question="Which location should I research (city, state or country)?",
                options=[],
                default_assumption="",
            )
        )
    return out


def heuristic_ambiguities(req: HiringRequest) -> list[Ambiguity]:
    """Fallback when the LLM is unavailable: generic one-word roles and bare US states."""
    out = []
    if req.role.strip().lower() in geo.GENERIC_ROLES:
        out.append(
            Ambiguity(
                field="role",
                issue=f"'{req.role}' covers several unrelated occupations.",
                question=f"What kind of {req.role.lower()}?",
                options=[],
                default_assumption=req.role,
            )
        )
    if req.region and not req.city and req.region.lower() in geo.US_STATES:
        out.append(
            Ambiguity(
                field="location",
                issue="A whole state, or one city in it?",
                question=f"The whole of {req.region}, or a specific city?",
                options=[f"Whole of {req.region}"],
                default_assumption=f"Whole of {req.region}",
            )
        )
    return out


def assess_clarity(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    req = state["request"]
    round_no = state.get("clarify_rounds", 0) + 1
    hard = deterministic_ambiguities(req)
    update: dict[str, Any] = {}
    if state.get("clarify_rounds", 0) >= T.MAX_CLARIFY_ROUNDS:
        # No more questions can be asked: what is still unclear becomes a recorded assumption,
        # so the cheap heuristics are enough and a model call would be wasted.
        soft = heuristic_ambiguities(req)
    else:
        try:
            res = runtime.context.llm.structured(
                ClarityAssessment,
                clarity_messages(
                    state.get("raw_request", ""), req, state.get("qa_log", []), round_no
                ),
            )
            soft = res.value.ambiguities
            update["models_used"] = [res.model]
        except StructuredOutputError as exc:
            soft = heuristic_ambiguities(req)
            update["warnings"] = [f"Clarity LLM unavailable, used heuristics ({exc})"]

    merged: list[Ambiguity] = []
    for amb in hard + [a for a in soft if a.field not in NEVER_ASK]:
        if all(m.field != amb.field for m in merged):  # one question per field
            merged.append(amb)
    questions = [
        ClarifyingQuestion(
            id=f"r{round_no}_q{i + 1}",
            field=a.field,
            question=a.question,
            why=a.issue,
            options=a.options,
            default_assumption=a.default_assumption,
        )
        for i, a in enumerate(merged[:3])
    ]
    update["pending_questions"] = questions
    return update


# ---- HITL pause #1 ------------------------------------------------------------------------------
def _normalise_answers(raw: Any, questions: list[ClarifyingQuestion]) -> dict[str, str]:
    """Accept {id: answer}, {index: answer}, [answers] or one string (applied to every question)."""
    if isinstance(raw, dict):
        raw = raw.get("answers", raw)
    if isinstance(raw, dict):
        out = {}
        for i, q in enumerate(questions):
            val = raw.get(q.id, raw.get(str(i), raw.get(i)))
            out[q.id] = "" if val is None else str(val)
        return out
    if isinstance(raw, list | tuple):
        return {q.id: str(raw[i]) if i < len(raw) else "" for i, q in enumerate(questions)}
    text = "" if raw is None else str(raw)
    return {q.id: text for q in questions}


def clarify(state: ScoutState) -> dict:
    """Pause and ask. Nothing happens before `interrupt()`: on resume LangGraph re-runs this node
    from the top, so the node must be free of side effects to resume correctly."""
    questions = state["pending_questions"]
    round_no = state.get("clarify_rounds", 0) + 1
    raw_answers = interrupt(
        {
            "type": "clarify",
            "round": round_no,
            "request": state.get("raw_request", ""),
            "questions": [q.model_dump() for q in questions],
        }
    )
    answers = _normalise_answers(raw_answers, questions)
    qa = [
        QAPair(
            round=round_no,
            question_id=q.id,
            question=q.question,
            answer=answers.get(q.id, "").strip(),
        )
        for q in questions
    ]
    return {"qa_log": qa, "clarify_rounds": round_no}


_VAGUE = re.compile(r"^\s*(|idk|i don'?t know|not sure|no idea|unsure|n/?a|\?+|-+)\s*$", re.I)


def incorporate_answers(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    round_no = state.get("clarify_rounds", 0)
    this_round = [q for q in state.get("qa_log", []) if q.round == round_no]
    if all(_VAGUE.match(q.answer) for q in this_round):
        return {"warnings": [f"Clarification round {round_no}: no usable answers."]}
    return _apply_answers(state, runtime, state.get("qa_log", []))


def _apply_answers(state: ScoutState, runtime: Runtime[ScoutContext], qa: list[QAPair]) -> dict:
    try:
        res = runtime.context.llm.structured(
            HiringRequest, incorporate_messages(state.get("raw_request", ""), state["request"], qa)
        )
        request, notes = keep_stated_fields(res.value, _user_text(state.get("raw_request", ""), qa))
        return {"request": request, "models_used": [res.model], "assumptions": notes}
    except StructuredOutputError as exc:
        return {"warnings": [f"Could not apply answers with the LLM ({exc}); kept the request"]}


def assume_defaults(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Still ambiguous after the last round: proceed on explicit, recorded assumptions."""
    round_no = state.get("clarify_rounds", 0)
    pending = [q for q in state.get("pending_questions", []) if q.default_assumption]
    assumed = [
        QAPair(
            round=round_no,
            question_id=q.id,
            question=q.question,
            answer=q.default_assumption,
            assumed=True,
        )
        for q in pending
    ]
    notes = [
        f'No clear answer to "{q.question}" after {round_no} round(s); assumed '
        f'"{q.default_assumption}".'
        for q in pending
    ]
    update = _apply_answers(state, runtime, state.get("qa_log", []) + assumed) if assumed else {}
    return {
        **update,
        "qa_log": assumed,
        "assumptions": update.get("assumptions", []) + notes,
        "warnings": update.get("warnings", []),
    }


# ---- resolution ---------------------------------------------------------------------------------
def resolve_request(state: ScoutState) -> dict:
    """Map the clarified request onto the jobs API. Pure code, no LLM."""
    req = state["request"]
    prefs = state.get("prefs") or UserPrefs()
    assumptions: list[str] = []
    country = req.country
    if not country:
        return {
            "abort_reason": "Could not determine which country to research. Please include "
            "a country or a well-known city in the request."
        }
    if not geo.is_supported_country(country):
        return {
            "abort_reason": f"Country '{country}' is not covered by the jobs data source. "
            f"Supported: {geo.supported_country_list()}."
        }
    local = geo.local_currency(country)
    if req.currency:
        report, source = req.currency, "user"
    elif prefs.currency:
        report, source = prefs.currency, "saved_preference"
        assumptions.append(f"Reporting pay in {report} from your saved preference.")
    else:
        report, source = local, "market_default"

    parts = [p for p in (req.city, req.region, geo.country_name(country)) if p]
    where = req.city or req.region
    metro = geo.metro_for(country, req.city, req.region)
    if metro:
        distance, area_terms = metro.radius_km, list(metro.regions)
        centre = where
        parts = [f"{centre} ({metro.name}, within {metro.radius_km} km)", geo.country_name(country)]
        assumptions.append(
            f"Searched within {metro.radius_km} km of {centre} to cover the {metro.name} job "
            f"market, which spans {', '.join(metro.regions)}."
        )
    else:
        distance = geo.CITY_RADIUS_KM if req.city else None
        area_terms = [req.region] if req.region else []
    return {
        "abort_reason": None,
        "resolved": ResolvedRequest(
            role=req.role,
            country_code=country,
            country_name=geo.country_name(country),
            where=where,
            location_label=", ".join(parts),
            region=req.region,
            city=req.city,
            distance_km=distance,
            area_terms=area_terms,
            metro=metro.name if metro else None,
            seniority=req.seniority,
            work_mode=req.work_mode,
            local_currency=local,
            report_currency=report,
            currency_source=source,
        ),
        "assumptions": assumptions,
    }
