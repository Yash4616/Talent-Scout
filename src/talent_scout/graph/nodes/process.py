"""The relevance gate: decide which fetched postings count before deciding if there are enough.

Order matters, cheapest first:
1. cross-post duplicates (code)
2. location check against Adzuna's area hierarchy (code)
3. excluded title words from the plan (code)
4. titles that contain the requested role itself (or a planned variant of it, such as
   "senior data analyst"): accepted (code), unless they carry a word that often marks a
   different job (intern, manager, trainer, course...)
5. everything else: one LLM judgement per DISTINCT title, not per posting, in batches
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict

from langgraph.runtime import Runtime

from talent_scout.analysis.dedupe import (
    dedupe,
    has_excluded_term,
    location_matches,
    matches_any_variant,
    normalize_title,
)
from talent_scout.analysis.text import tokens
from talent_scout.config import Thresholds as T
from talent_scout.graph.context import ScoutContext
from talent_scout.graph.state import ScoutState
from talent_scout.llm.router import StructuredOutputError
from talent_scout.prompts.search import relevance_messages
from talent_scout.schemas.analysis import TitleRelevanceBatch
from talent_scout.schemas.common import Seniority

# Internships are a different hiring market (and their stipends would drag the pay figures
# down). The relevance prompt says so, but a live eval still saw "Data Analyst Intern" accepted,
# so code excludes them unless an internship was asked for.
INTERNSHIP_WORDS = {
    "intern",
    "internship",
    # the same in the other languages of Adzuna's countries, accents folded and the plural "s"
    # stripped as tokens() does ("Prácticas" -> "practica"); "stage" is left out, as it is
    # also an English title word ("Stage Manager")
    "praktikum",
    "praktikant",
    "praktikantin",
    "werkstudent",
    "werkstudentin",
    "stagiaire",
    "stagiair",
    "becario",
    "becaria",
    "practica",
    "pasante",
    "pasantia",
    "tirocinio",
    "tirocinante",
    "stagista",
    "estagio",
    "estagiario",
    "estagiaria",
    "stazysta",
    "stazystka",
}


def folded_tokens(text: str) -> set[str]:
    """tokens() after removing accents, so "Prácticas" and "Stażysta" are read whole (tokens()
    alone keeps only a-z letters and would split them)."""
    return tokens(unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode())


LOCATION_FILTER_MAX_DROP = 0.8  # dropping more than this suggests a naming mismatch, not data

# A title can contain the searched words and still be a different job: an internship, a manager
# of the function, or a training-course advert ("Data Analyst Trainer", "Data Analyst Course").
# Such titles are never auto-accepted; the LLM judges them like any unmatched title.
REVIEW_WORDS = {
    "intern",
    "internship",
    "trainee",
    "apprentice",
    "apprenticeship",
    "manager",
    "director",
    "head",
    "vp",
    "trainer",
    "training",
    "instructor",
    "teacher",
    "faculty",
    "tutor",
    "course",
    "mentor",
    "lecturer",
    "professor",
}


# Titles the model skipped are asked again in lists of this size, for at most this many rounds.
RELEVANCE_REASK_SIZE = 10
RELEVANCE_REASKS = 2


def _align(judgements, display: list[str]) -> dict:
    """Map each verdict to its title. The echoed title text decides; the index is only trusted
    when it points at that same title, so a model that numbers from 1 cannot shift verdicts
    onto neighbouring titles. Unmatched verdicts are dropped (those titles stay unverified)."""
    by_title = {normalize_title(t): i for i, t in enumerate(display)}
    out = {}
    for j in judgements:
        idx = by_title.get(normalize_title(j.title)) if j.title else None
        index_ok = 0 <= j.index < len(display) and (
            not j.title or normalize_title(display[j.index]) == normalize_title(j.title)
        )
        if idx is None and index_ok:
            idx = j.index
        if idx is not None:
            out.setdefault(idx, j)
    return out


def needs_review(title: str, role: str) -> bool:
    return bool((tokens(title) & REVIEW_WORDS) - tokens(role))


JOBS_API_FAILED = (
    "The jobs API failed on every search, so there is no data to research ({errors}). No brief "
    "was written: a brief built from zero postings would read as a market with no jobs. Check "
    "ADZUNA_APP_ID and ADZUNA_APP_KEY in .env, or try again in a few minutes."
)


def search_failures(state: ScoutState) -> tuple[list[str], int]:
    """Errors of this fetch round's searches, and how many searches the round made."""
    round_no = state.get("broaden_count", 0)
    attempts = [a for a in state.get("fetch_log") or [] if a.round == round_no]
    return [a.error for a in attempts if a.error], len(attempts)


def process_postings(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    plan, resolved = state["plan"], state["resolved"]
    postings = list((state.get("postings") or {}).values())
    excluded: dict[str, str] = {}
    warnings: list[str] = []
    models: list[str] = []

    # A jobs API that fails every search (rejected keys, an outage, a rate limit that outlasted
    # the client's retries) is not a market with no jobs. Broadening would only repeat the
    # failing calls, so the run stops and says why instead of writing a zero-postings brief.
    errors, searches = search_failures(state)
    if errors:
        kinds = "; ".join(dict.fromkeys(e[:120] for e in errors))
        if not postings and len(errors) == searches:
            return {
                "relevant_ids": [],
                "excluded": {},
                "enough_postings": False,
                "abort_reason": JOBS_API_FAILED.format(errors=kinds),
            }
        warnings.append(
            f"{len(errors)} of {searches} searches in fetch round {state.get('broaden_count', 0)} "
            f"failed ({kinds}); counts may understate the market."
        )

    kept, dups = dedupe(postings)
    excluded.update({pid: f"duplicate of {keep}" for pid, keep in dups.items()})

    # Location: skip the filter if it would wipe out the sample (likely a spelling mismatch
    # such as Bangalore/Bengaluru in the hierarchy), and say so.
    if plan.require_area_terms and kept:
        verdicts = {p.id: location_matches(p, plan.require_area_terms) for p in kept}
        failing = [pid for pid, ok in verdicts.items() if ok is False]
        if len(failing) / len(kept) > LOCATION_FILTER_MAX_DROP:
            warnings.append(
                f"Location check skipped: it would have removed {len(failing)} of {len(kept)} "
                f"postings for not listing {plan.require_area_terms}, which suggests a naming "
                "mismatch rather than wrong locations."
            )
        else:
            excluded.update(
                {pid: f"outside {', '.join(plan.require_area_terms)}" for pid in failing}
            )
            kept = [p for p in kept if verdicts[p.id] is not False]

    # Titles
    # Only titles that contain the requested role itself are accepted without a check. Other
    # planned variants ("reporting analyst", "application engineer") find postings, but those
    # titles are judged by the LLM: an alternate title can also name a different job.
    accept_variants = [
        v for v in plan.title_variants if matches_any_variant(v, [resolved.role])
    ] or [resolved.role]
    if resolved.seniority:  # with a seniority requested, only the seniority variant auto-accepts
        accept_variants = [v for v in accept_variants if resolved.seniority.value in v.lower()]
    wants_interns = resolved.seniority == Seniority.INTERN or bool(
        folded_tokens(resolved.role) & INTERNSHIP_WORDS
    )
    relevant, undecided = [], defaultdict(list)
    for p in kept:
        term = has_excluded_term(p.title, plan.exclude_terms)
        if term:
            excluded[p.id] = f"title contains excluded term '{term}'"
        elif not wants_interns and folded_tokens(p.title) & INTERNSHIP_WORDS:
            excluded[p.id] = "internship (not requested)"
        elif (
            accept_variants
            and matches_any_variant(p.title, accept_variants)
            and not needs_review(p.title, resolved.role)
        ):
            relevant.append(p.id)
        else:
            undecided[normalize_title(p.title)].append(p)

    titles = list(undecided)
    seniority = resolved.seniority.value if resolved.seniority else None

    def judge(display: list[str]) -> dict:
        res = runtime.context.llm.structured(
            TitleRelevanceBatch,
            relevance_messages(resolved.role, seniority, display),
            role="extraction",
        )
        models.append(res.model)
        return _align(res.value.judgements, display)

    for start in range(0, len(titles), T.TITLE_BATCH_SIZE):
        chunk = titles[start : start + T.TITLE_BATCH_SIZE]
        display = [undecided[t][0].title for t in chunk]
        verdict: dict = {}
        error: StructuredOutputError | None = None
        try:
            verdict = judge(display)
        except StructuredOutputError as exc:
            error = exc
        # Models sometimes stop early on a list (live runs returned 10 verdicts for 60 titles,
        # and 2 for 19). Ask again for just the skipped titles, in short lists, at most twice.
        for _ in range(RELEVANCE_REASKS):
            skipped = [i for i in range(len(chunk)) if i not in verdict]
            if not skipped or (error and not verdict):
                break  # nothing left, or the providers are failing outright
            progress = False
            for s in range(0, len(skipped), RELEVANCE_REASK_SIZE):
                part = skipped[s : s + RELEVANCE_REASK_SIZE]
                try:
                    again = judge([display[i] for i in part])
                except StructuredOutputError as exc:
                    error = exc
                    continue
                progress = progress or bool(again)
                verdict.update({part[j]: v for j, v in again.items()})
            if not progress:
                break
        if error and len(verdict) < len(chunk):
            warnings.append(
                f"Title relevance check failed for {len(chunk) - len(verdict)} titles; they "
                f"were kept unverified ({error})."
            )
        for i, key in enumerate(chunk):
            judgement = verdict.get(i)
            for p in undecided[key]:
                if judgement is None or judgement.relevant:
                    relevant.append(p.id)
                else:
                    excluded[p.id] = f"title judged a different role: {judgement.reason}"
        missing = len(chunk) - len(verdict)
        if verdict and missing and not error:
            warnings.append(f"{missing} titles got no relevance judgement and were kept.")

    return {
        "relevant_ids": relevant,
        "excluded": excluded,
        "enough_postings": len(relevant) >= T.MIN_RELEVANT_POSTINGS,
        "warnings": warnings,
        "models_used": models,
    }
