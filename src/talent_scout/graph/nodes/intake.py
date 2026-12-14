"""Long-term memory, intake, the clarify pause (HITL #1) and request resolution."""

from __future__ import annotations

import re
import string
from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from talent_scout.analysis import geo
from talent_scout.analysis.text import normalize, tokens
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


# ---- a request that names no job role ---------------------------------------------------------
# "jobs in Texas", "hiring in Bangalore", "Texas", "": nothing to research until the user names a
# role. Code decides this (never the LLM alone), asks for the role without a clarity-model call,
# and ends the run if no role is given: a role is never assumed or invented.
NO_ROLE = "none"  # the role placeholder; the intake and incorporate prompts use the same word
ROLE_OPTIONS = [
    "Software Engineer",
    "Data Analyst",
    "Accountant",
    "Registered Nurse",
    "Sales Manager",
]
NO_ROLE_ABORT = (
    "The request does not name a job role, so there is nothing to research. Start a new run "
    "with a role and a place, for example 'Data Analyst, Bangalore'."
)
# Words that never name a role on their own. Seniority words stay out ("Executive", "Intern" and
# "Director" are real job titles), and so do US state abbreviations ("CA" is Chartered Accountant).
_FILLER = tokens(
    "a an the in at for of on to near around within from with based and or me my i we our please "
    "show find get give list search looking look want need what which who is are there "
    "any all some anything everything something whatever job jobs hiring hire hires recruit "
    "recruiting role roles position positions vacancy vacancies opening openings "
    "opportunity opportunities career careers employment none na n/a null unknown unspecified "
    "not specified stated given general various tbd empty request requests"
)
_CONTEXT = tokens(
    "remote hybrid onsite on-site wfh office anywhere everywhere nationwide whole entire across "
    "state city country area region pay salary salaries wage wages currency usd inr gbp eur cad "
    "aud sgd nzd zar chf brl mxn pln market brief"
)
_NON_ROLE = _FILLER | _CONTEXT
_KNOWN_PLACES = (
    tokens(" ".join(geo.US_STATES))
    | tokens(" ".join(name for name, _ in geo.ADZUNA_COUNTRIES.values()))
    | {"us", "usa", "uk", "america", "britain", "england"}
)
_NO_ROLE_PHRASE = re.compile(
    r"^\s*(?:any\s+)?(?:jobs?|hiring|vacancies|openings|roles?|positions?)\s+"
    r"(?:in|at|near|around)\s+(?P<place>.+?)\s*$",
    re.I,
)


_WORD_EDGES = string.punctuation + "…·•«»¿¡।॥"


def _script_words(text: str) -> set[str]:
    """Whole words with letters outside ASCII ("डेटा", "Инженер", "Zürich"). tokens() reads
    only a-z and digits, so without these a request or an answer written in another script
    would look empty (no role) and never reach the model."""
    words = (w.strip(_WORD_EDGES) for w in normalize(text).split())
    return {w for w in words if any(ch.isalpha() and not ch.isascii() for ch in w)}


def _stated_places(req: HiringRequest) -> str:
    country = geo.country_name(req.country) if geo.is_supported_country(req.country) else None
    stated = (req.location_text, req.city, req.region, country)
    return " ".join(p for p in stated if p)


def _place_words(req: HiringRequest) -> set[str]:
    return _KNOWN_PLACES | tokens(_stated_places(req))


def _role_words(text: str, req: HiringRequest) -> set[str]:
    """Words in `text` that could name a role: not filler, pay, work mode or a place. Words in
    another script are kept whole (they can't be checked against the word lists), except the
    stated place itself."""
    stated = _stated_places(req)
    return (tokens(text) - _NON_ROLE - _place_words(req)) | (
        _script_words(text) - _script_words(stated)
    )


def role_absent(req: HiringRequest) -> bool:
    """True when the parsed role is a placeholder ("none", "Jobs", "Any"), a place or empty."""
    return not _role_words(req.role, req)


def _named_in(role: str, answer: str, req: HiringRequest) -> bool:
    """True if one answer to a role question names `role`: a shared word, a shared stem
    ('nursing' -> 'Nurse'), a word in another script (it can't be compared letter by letter
    with a role the model may have translated), or, only when it is the whole answer (filler
    and places aside), an abbreviation ('SWE' -> 'Software Engineer', 'RN' -> 'Registered
    Nurse'). A loose abbreviation test on every word let 'SF' or 'LA' name almost any role."""
    said = _role_words(answer, req)
    if any(not w.isascii() for w in said):
        return True
    parts = re.findall(r"[a-z0-9+#]+", role.lower())
    if not parts:
        return False
    stems = tokens(role)
    for word in said:
        if word in stems or any(
            len(word) >= 4 and len(s) >= 4 and word[:4] == s[:4] for s in stems
        ):
            return True
    if len(said) != 1:
        return False
    [word] = said
    initials, letters = "".join(p[0] for p in parts), "".join(parts)
    return 2 <= len(word) <= 4 and (word == initials or _abbreviates(word, letters))


def _abbreviates(short: str, letters: str) -> bool:
    if short[0] != letters[0]:
        return False
    it = iter(letters)
    return all(ch in it for ch in short)


def _without_role(req: HiringRequest, note: str | None) -> tuple[HiringRequest, list[str]]:
    return req.model_copy(update={"role": NO_ROLE}), [note] if note else []


def check_role_stated(req: HiringRequest, raw: str) -> tuple[HiringRequest, list[str]]:
    """After intake: keep the role only if the request names one, else use the NO_ROLE marker."""
    if role_absent(req):
        return _without_role(req, None)
    if not _role_words(raw, req):  # the model filled in a role the user never wrote
        return _without_role(
            req, f"Ignored role '{req.role}': the request does not name a job role."
        )
    return req, []


def check_role_answered(req: HiringRequest, qa: list[QAPair]) -> tuple[HiringRequest, list[str]]:
    """After answers to a request that had no role: keep the role only if the user's answers
    to a role question name it. Answers to other questions don't count ("SF" for the city is
    not "Software Engineer"), nor do assumed defaults (a role is never assumed)."""
    if role_absent(req):
        return _without_role(req, None)
    answers = [q.answer for q in qa if q.field == "role" and not q.assumed]
    if not any(_named_in(req.role, answer, req) for answer in answers):
        return _without_role(req, f"Ignored role '{req.role}': your answers do not name it.")
    return req, []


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
    """Used only when no LLM is reachable: 'Role, Location' split on the first comma
    ('jobs in Texas' style requests have no role)."""
    no_role = _NO_ROLE_PHRASE.match(raw)
    if no_role:
        role, loc = NO_ROLE, no_role["place"]
    else:
        role, _, loc = raw.partition(",")
    loc = loc.strip() or None
    region = loc if loc and loc.lower() in geo.US_STATES else None
    return HiringRequest(
        role=role.strip() or raw.strip() or NO_ROLE,
        location_text=loc,
        region=region,
        country="us" if region else None,
        city=None if region else loc,
    )


def intake(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    raw = (state.get("raw_request") or "").strip()
    if not any(ch.isalpha() for ch in raw) or (tokens(raw) | _script_words(raw)) <= _FILLER:
        # empty, punctuation only, or only words like "jobs" / "hiring": nothing for the model
        # to parse, so don't call it. The clarify step asks for the role and the place. Text in
        # another script ("डेटा एनालिस्ट, मुंबई") always goes to the model.
        return {"request": HiringRequest(role=NO_ROLE)}
    try:
        res = runtime.context.llm.structured(HiringRequest, intake_messages(raw))
        request, notes = keep_stated_fields(res.value, raw)
        request, role_notes = check_role_stated(request, raw)
        return {"request": request, "models_used": [res.model], "assumptions": notes + role_notes}
    except StructuredOutputError as exc:
        request, _ = check_role_stated(fallback_parse(raw), raw)
        return {
            "request": request,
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
                options=["United States", "United Kingdom", "India", "Canada", "Australia"],
                default_assumption="",  # no safe default: the run stops rather than guess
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
                options=[
                    f"Whole of {req.region}",
                    *geo.US_STATE_CITIES.get(req.region.lower(), ())[:4],
                ],
                default_assumption=f"Whole of {req.region}",
            )
        )
    return out


def missing_role_ambiguity(round_no: int) -> Ambiguity:
    return Ambiguity(
        field="role",
        issue="The request does not name a job role, and the brief is built from the postings "
        "for one role.",
        question=(
            "I still need a job role to research. Which role is it?"
            if round_no > 1
            else "Which job role should I research?"
        ),
        options=list(ROLE_OPTIONS),
        default_assumption="",  # never assumed: with no role the run stops instead
    )


def _unanswered(ambiguities: list[Ambiguity], qa: list[QAPair]) -> list[Ambiguity]:
    """Heuristic questions minus those the user already answered. A "whole of Utah" answer
    leaves the city empty, so the "whole state or a city?" rule would otherwise ask again
    (the clarity model is told not to re-ask; the code rules need the same check)."""
    answered = {q.field for q in qa if not q.assumed and not _VAGUE.match(q.answer)}
    return [a for a in ambiguities if a.field not in answered]


def assess_clarity(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    req = state["request"]
    round_no = state.get("clarify_rounds", 0) + 1
    hard = deterministic_ambiguities(req)
    update: dict[str, Any] = {}
    qa = state.get("qa_log", [])
    if role_absent(req):
        # The answer is already known: the role must be asked. No clarity-model call; the cheap
        # location rules ride along so the user can answer everything in one round. Once the
        # rounds are used up nothing is asked and resolve_request ends the run.
        if state.get("clarify_rounds", 0) >= T.MAX_CLARIFY_ROUNDS:
            return {"pending_questions": []}
        hard = [missing_role_ambiguity(round_no), *hard]
        # the "whole state or a city?" rule only in the first round, so an answer is not re-asked
        soft = [a for a in heuristic_ambiguities(req) if a.field == "location" and round_no == 1]
    elif state.get("clarify_rounds", 0) >= T.MAX_CLARIFY_ROUNDS:
        # No more questions can be asked: what is still unclear becomes a recorded assumption,
        # so the cheap heuristics are enough and a model call would be wasted.
        soft = _unanswered(heuristic_ambiguities(req), qa)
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
            soft = _unanswered(heuristic_ambiguities(req), qa)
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
            field=q.field,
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
    had_no_role = role_absent(state["request"])
    try:
        res = runtime.context.llm.structured(
            HiringRequest, incorporate_messages(state.get("raw_request", ""), state["request"], qa)
        )
        request, notes = keep_stated_fields(res.value, _user_text(state.get("raw_request", ""), qa))
        if had_no_role:
            request, role_notes = check_role_answered(request, qa)
            notes = notes + role_notes
        return {"request": request, "models_used": [res.model], "assumptions": notes}
    except StructuredOutputError as exc:
        update: dict[str, Any] = {
            "warnings": [f"Could not apply answers with the LLM ({exc}); kept the request"]
        }
        typed = _typed_role(state, qa) if had_no_role else None
        if typed:  # the role was asked and answered: use it as typed rather than lose it
            update["request"] = state["request"].model_copy(update={"role": typed})
        return update


def _typed_role(state: ScoutState, qa: list[QAPair]) -> str | None:
    """The user's latest usable answer to a role question, as typed (used when no LLM is up)."""
    role_ids = {q.id for q in state.get("pending_questions", []) if q.field == "role"}
    for q in reversed(qa):
        if q.question_id in role_ids and not q.assumed and not _VAGUE.match(q.answer):
            role = " ".join(q.answer.split())
            if _role_words(role, state["request"]):
                return role
    return None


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
            field=q.field,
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
_MODE_WORDS = {WorkMode.REMOTE: "remote", WorkMode.HYBRID: "hybrid", WorkMode.ONSITE: "on-site"}


def unfiltered_request_notes(req: HiringRequest) -> list[str]:
    """Run notes for what the user asked for that the search cannot apply, so nothing in the
    request is silently ignored: the jobs API has no work-mode filter, and other stated details
    are kept as notes only."""
    notes = []
    word = _MODE_WORDS.get(req.work_mode) if req.work_mode else None
    if word:
        notes.append(
            f"{word.capitalize()} work was requested; the jobs API cannot filter by work mode, "
            f"so postings of every work mode were used, and the work-mode finding (when "
            f"postings state a mode) shows how many state {word}."
        )
    details = [d.strip() for d in req.extra_details if d and d.strip()]
    if details:
        listed = "; ".join(f'"{d}"' for d in details)
        notes.append(
            f"Also noted from the request: {listed}. These were recorded but not used as a "
            "search filter; the brief covers every relevant posting for the role and location."
        )
    return notes


def resolve_request(state: ScoutState) -> dict:
    """Map the clarified request onto the jobs API. Pure code, no LLM."""
    req = state["request"]
    prefs = state.get("prefs") or UserPrefs()
    assumptions: list[str] = []
    if role_absent(req):  # still no role after the clarify rounds: stop, never invent one
        return {"abort_reason": NO_ROLE_ABORT}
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
        "assumptions": assumptions + unfiltered_request_notes(req),
    }
