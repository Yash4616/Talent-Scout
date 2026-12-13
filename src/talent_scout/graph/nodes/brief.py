"""Brief generation with a closed validation loop.

write_brief    -> LLM writes ONLY the narrative (BriefNarrative), from computed insights
validate_brief -> code checks structure, choices and that every number is grounded
                  (failures loop back to write_brief with the errors, at most N attempts)
template_brief -> deterministic narrative if the LLM can't pass validation
finalize       -> assembles MarketBrief: counts, confidence and bands copied from computed
                  values, never from the model; renders Markdown
"""

from __future__ import annotations

from datetime import UTC

from langgraph.runtime import Runtime

from talent_scout.analysis.grounding import allowed_from, sentence_count, ungrounded_numbers
from talent_scout.analysis.insights import fmt_pct
from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import StructuredOutputError
from talent_scout.prompts import PROMPT_VERSION
from talent_scout.prompts.analysis import brief_messages
from talent_scout.render.markdown import render_markdown
from talent_scout.schemas.brief import (
    BriefInsight,
    BriefNarrative,
    HiringOutlook,
    InsightText,
    LeadSkill,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)

MIN_SALARIES_FOR_BAND = 5


def _candidates(state: ScoutState) -> tuple[list[str], list[str]]:
    stats = state["stats"]
    titles = [t.title for t in stats.top_titles] or [state["resolved"].role]
    skills = [s.skill for s in stats.skills]
    return titles, skills


def _payload(state: ScoutState) -> dict:
    titles, skills = _candidates(state)
    outlook = state["outlook"]
    return {
        "role": state["resolved"].role,
        "location": state["plan"].location_label,
        "outlook": {"label": outlook.label.value, "signals": outlook.signals},
        "insights": [
            {
                "id": i.id,
                "dimension": i.dimension,
                "confidence": i.confidence.value,
                "facts": i.facts,
                "reference_wording": i.default_text,
            }
            for i in state["insights"]
        ],
        "title_candidates": titles,
        "skill_candidates": skills,
        "caveats": state.get("warnings", [])[-5:],
    }


def write_brief(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    attempts = state.get("brief_attempts", 0) + 1
    feedback = state.get("brief_errors") if attempts > 1 else None
    try:
        res = runtime.context.llm.structured(
            BriefNarrative, brief_messages(_payload(state), feedback)
        )
        return {"narrative": res.value, "brief_attempts": attempts, "models_used": [res.model]}
    except StructuredOutputError as exc:
        return {
            "narrative": None,
            "brief_attempts": T.MAX_BRIEF_ATTEMPTS,
            "brief_errors": [f"brief LLM unavailable: {exc}"],
        }


def _allowed_numbers(state: ScoutState):
    stats, outlook = state["stats"], state["outlook"]
    d, s = stats.demand, stats.salary
    numbers = [
        d.relevant_postings,
        d.unique_employers,
        d.window_days,
        d.posted_last_7d,
        d.raw_postings_fetched,
        d.analysed_postings,
        stats.extraction_coverage,
        d.postings_per_week,
        d.adzuna_reported_total,
        d.estimated_relevant_total,
        d.estimated_per_week,
        d.median_age_days,
        s.disclosed_postings,
        s.analysed_postings,
        s.median,
        s.p25,
        s.p75,
        *[sk.postings for sk in stats.skills],
        *[e.postings for e in d.top_employers],
    ]
    shares = [s.disclosure_share, d.top5_employer_share, *[sk.share for sk in stats.skills]]
    # the caveats are shown to the model too (see _payload), so their figures may be quoted
    caveats = state.get("warnings", [])[-5:]
    # Definitional numbers, not claims: the searched area ("within 100 km"), the recency bucket
    # ("last 7 days") and the names of the statistics used ("25th-75th percentile", "95% CI").
    structural = [state["plan"].location_label, "7 days", "25th 50th 75th percentile", "95%"]
    facts = (
        [v for i in state["insights"] for v in i.facts.values()]
        + outlook.signals
        + caveats
        + structural
    )
    return allowed_from(
        [n for n in numbers if n is not None], [x for x in shares if x is not None], facts
    )


def validate_brief(state: ScoutState) -> dict:
    n = state.get("narrative")
    if n is None:
        return {"brief_errors": state.get("brief_errors") or ["no narrative produced"]}
    errors: list[str] = []
    titles, skills = _candidates(state)
    expected = [i.id for i in state["insights"]]
    got = [x.insight_id for x in n.insights]
    if sorted(got) != sorted(expected):
        errors.append(f"insights must have exactly these ids, once each: {expected}; got {got}")
    sc = sentence_count(n.summary)
    if not 2 <= sc <= 3:
        errors.append(f"summary must be 2-3 sentences; it has {sc}")
    if "\n" in n.outlook_reason.strip():
        errors.append("outlook_reason must be a single line")
    if n.suggested_title not in titles:
        errors.append(f"suggested_title must be exactly one of {titles}")
    if skills:  # with no skill data there is nothing to choose; finalize keeps only real skills
        bad_skills = [s for s in n.lead_skills if s not in skills]
        if bad_skills:
            errors.append(f"lead_skills {bad_skills} are not in skill_candidates {skills}")
        need = min(3, len(skills))
        if len(set(n.lead_skills) & set(skills)) < need:
            errors.append(f"choose at least {need} lead_skills from skill_candidates")
    allowed = _allowed_numbers(state)
    texts = [("summary", n.summary), ("outlook_reason", n.outlook_reason)] + [
        (f"insight {x.insight_id}", x.text) for x in n.insights
    ]
    for where, text in texts:
        bad = ungrounded_numbers(text, allowed)
        if bad:
            errors.append(
                f"{where} contains numbers not in the facts: {bad}. "
                "Use only the given figures, copied exactly"
            )
    return {"brief_errors": errors}


def template_brief(state: ScoutState) -> dict:
    """Deterministic narrative: plain, but correct by construction."""
    titles, skills = _candidates(state)
    insights = {i.id: i for i in state["insights"]}
    stats, outlook = state["stats"], state["outlook"]
    parts = [insights["demand_volume"].default_text]
    if "salary_range" in insights:
        parts.append(insights["salary_range"].default_text)
    elif "pay_disclosure" in insights:
        parts.append(insights["pay_disclosure"].default_text)
    if stats.skills:
        parts.append(
            "Most requested skills: "
            + ", ".join(f"{s.skill} ({fmt_pct(s.share)})" for s in stats.skills[:3])
            + "."
        )
    narrative = BriefNarrative(
        summary=" ".join(parts[:3]),
        insights=[InsightText(insight_id=i.id, text=i.default_text) for i in state["insights"]],
        outlook_reason=f"{outlook.label.value}: " + "; ".join(outlook.signals[:3]),
        suggested_title=titles[0],
        lead_skills=skills[:5],
    )
    return {
        "narrative": narrative,
        "brief_generation": "template",
        "warnings": [
            "The brief text uses the deterministic template because the LLM draft "
            f"failed validation: {'; '.join(state.get('brief_errors') or [])[:300]}"
        ],
    }


def _salary_band(state: ScoutState) -> tuple[SalaryBand | None, str]:
    s = state["stats"].salary
    sal = next((i for i in state["insights"] if i.id == "salary_range"), None)
    if s.median is None or s.disclosed_postings < MIN_SALARIES_FOR_BAND or sal is None:
        return None, (
            f"Only {s.disclosed_postings} of {s.analysed_postings} postings disclose "
            "pay, too few to recommend a band. Benchmark with the client's own data."
        )
    note = (
        f"P25-P75 of {s.disclosed_postings} employer-disclosed salaries, annualised, in "
        f"{s.currency}. {s.predicted_excluded} job-board estimates excluded."
    )
    if s.fx:
        note += (
            f" Converted from {s.fx.from_currency} at {s.fx.rate:.4g} "
            f"({s.fx.source}, {s.fx.rate_date})."
        )
    return SalaryBand(
        currency=s.currency,
        low=s.p25,
        median=s.median,
        high=s.p75,
        based_on_postings=s.disclosed_postings,
        confidence=sal.confidence,
    ), note


def finalize(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    n: BriefNarrative = state["narrative"]
    resolved, stats, outlook = state["resolved"], state["stats"], state["outlook"]
    texts = {x.insight_id: x.text for x in n.insights}
    generation = state.get("brief_generation") or (
        "llm" if state.get("brief_attempts", 1) <= 1 else "llm_after_retry"
    )
    band, band_note = _salary_band(state)
    skill_stats = {s.skill: s for s in stats.skills}
    top_title = next((t for t in stats.top_titles if t.title == n.suggested_title), None)
    brief = MarketBrief(
        role=resolved.role,
        location=state["plan"].location_label,
        summary=n.summary,
        insights=[
            BriefInsight(
                id=i.id,
                dimension=i.dimension,
                text=texts.get(i.id, i.default_text),
                confidence=i.confidence,
                confidence_reason=i.confidence_reason,
                n_postings=i.n_postings,
                supporting_posting_ids=i.supporting_posting_ids,
                supporting_total=i.supporting_total,
            )
            for i in state["insights"]
        ],
        recommendations=Recommendations(
            suggested_title=n.suggested_title,
            title_basis=(
                f"Most common title wording: {top_title.postings} of "
                f"{stats.demand.relevant_postings} relevant postings"
                if top_title
                else "Requested role title (no posting data)"
            ),
            salary_band=band,
            salary_note=band_note,
            lead_skills=[
                LeadSkill(skill=s, share=skill_stats[s].share, postings=skill_stats[s].postings)
                for s in n.lead_skills
                if s in skill_stats
            ],
        ),
        hiring_outlook=HiringOutlook(
            label=outlook.label,
            reason=n.outlook_reason,
            signals=outlook.signals,
            confidence=outlook.confidence,
        ),
        run_notes=_run_notes(state, generation, runtime),
    )
    return {
        "brief": brief,
        "brief_markdown": render_markdown(brief),
        "brief_generation": generation,
    }


def _run_notes(state: ScoutState, generation: str, runtime: Runtime[ScoutContext]) -> RunNotes:
    warnings = list(state.get("warnings", []))
    warnings += state.get("batch_failures", [])
    drops = state.get("evidence_drops", 0)
    if drops:
        warnings.append(
            f"{drops} extracted facts were discarded because their quoted evidence "
            "did not appear in the posting text."
        )
    excluded = state.get("excluded") or {}
    reasons: dict[str, int] = {}
    for r in excluded.values():
        key = r.split(":")[0].split(" of ")[0]
        reasons[key] = reasons.get(key, 0) + 1
    assumptions = list(state.get("assumptions", []))
    if reasons:
        assumptions.append(
            "Excluded postings: " + ", ".join(f"{k} ({v})" for k, v in reasons.items()) + "."
        )
    assumptions.append(
        "Pay is annualised (hour x2080, day x260, week x52, month x12) and job-board "
        "salary estimates are excluded; only employer-disclosed pay is used."
    )
    assumptions.append(
        "Hiring outlook is based on employer demand in postings only; no "
        "candidate-supply data is available."
    )
    return RunNotes(
        request_text=state.get("raw_request", ""),
        questions_asked=state.get("qa_log", []),
        plan_review=state.get("plan_review", ""),
        assumptions=assumptions,
        postings_fetched=len(state.get("postings") or {}),
        postings_relevant=len(state.get("relevant_ids") or []),
        postings_analysed=state["stats"].extraction_coverage,
        broaden_rounds=state.get("broaden_count", 0),
        enough_postings=bool(state.get("enough_postings")),
        fetch_attempts=state.get("fetch_log", []),
        warnings=list(dict.fromkeys(warnings)),
        models_used=sorted(set(state.get("models_used", []))),
        prompt_version=PROMPT_VERSION,
        brief_generation=generation,  # type: ignore[arg-type]
        data_source="Adzuna job search API (live postings)",
        generated_at=runtime.context.now().astimezone(UTC),
    )
