# Talent Market Scout: design write-up

## Architecture

The agent is a single, flat LangGraph `StateGraph` of 24 nodes. Every decision is a conditional
edge defined in `graph/routing.py`, not an `if` hidden inside a node. Both required decisions
are explicit edges:
- *request clear?* (`route_after_assessment`);
- *enough relevant postings?* (`route_enough_postings`): proceed, broaden (at most 2 times), or
  continue with what we have and say so.

**Core rule: the LLM decides and extracts; Python counts.** The model does the parts that need
language understanding:
- parsing and disambiguating the request;
- planning title variants;
- driving the `search_jobs` tool;
- judging title relevance;
- extracting skills (each with a verbatim quote);
- phrasing the brief.

It never produces a statistic. Medians, shares, confidence tags and the outlook label are
computed in `analysis/`, and the final `MarketBrief` copies them from code. A grounding validator
parses every number in the LLM's text and rejects drafts that cite anything not computed.

**State design:**
- One `TypedDict` of Pydantic values, grouped by stage.
- Explicit reducers wherever two nodes or parallel workers write: `operator.add` for logs, a
  dict merge for postings and extractions.
- Postings live in typed state, not in `messages`, so the model's context stays small.
- Dependencies (LLM router, jobs client, caches, clock) are injected through LangGraph's runtime
  `context`. Nothing unserialisable enters the checkpoint, and tests swap in fakes without
  patching.

**Fetch design:**
- Plan, then execute: each round opens with every approved title variant searched in parallel
  by code. In live runs the Groq model made one search per turn even when asked to batch, which
  cost a model round-trip per search. The model then sees the results and chooses any further
  searches, or stops. Location and date window come from the approved plan, so the model
  can't drift to a place the user didn't ask for.
- Title-only search keeps results on-role (Data Analyst, Delhi: 17 precise postings instead
  of 47 mixed ones). The first broaden adds description search.

**Analysis design:**
- Analysis fans out with `Send` over token-budgeted batches.
- A failed batch is split once and retried, then reported.

## Human-in-the-loop

There are two pauses, both `interrupt()` inside a dedicated node that has no side effects before
the interrupt. That matters because LangGraph re-runs the node from the top on resume.

1. **`clarify`**
   - The questions were computed earlier, in `assess_clarity`.
   - Code-enforced rules always ask about unsupported or missing locations. The prompt and a
     code filter stop questions about seniority or currency (the brief covers all levels, in
     local currency).
   - Resume accepts `{question_id: answer}`, a list, or a plain string. Answers go into
     `qa_log`.
   - A vague answer ("not sure") gets one narrower follow-up. After 2 rounds the agent proceeds
     on each question's default and records it as an assumption.
2. **`review_plan`** (optional, and remembered per user)
   - The user can approve, cancel, or edit the plan.
   - An edit is validated by a Pydantic model that rejects unknown fields. A rejected edit
     loops back to the same pause with the error shown.

Resuming uses `Command(resume=...)` on the same `thread_id`. A `SqliteSaver` makes this work
across process restarts and browser refreshes; one test resumes on a brand-new graph instance.
A `Store` remembers currency and plan-review preferences across threads.

## Failure modes (be honest)

Measured by the live eval suite (`pytest tests/evals -m llm`, one run on 2026-12-14, prompt
version .12; full table in `docs/eval_results.md`): 59 of 63 cases passed.
- Clarity (ask or skip, 16/16), country parsing (16/16), skill merging (12/12) and both
  end-to-end runs (LLM-written brief, valid on the first attempt) passed every case.
- Title relevance: 24/25. The miss accepted "Data Analyst Intern"; internships are now
  excluded by code unless one was requested.
- Extraction: every posting returned, work mode and pay text 5/5, but expected skills were all
  found in only 2 of 5 postings ("pandas" inside "Python (pandas)", "CI/CD", "bank
  reconciliation" were missed) and 1 of 5 had a quote that was not verbatim (dropped by the
  check). I tried counting a skill the model found elsewhere in the run wherever its exact
  words appeared, and dropped it: in the Austin sample it lifted "Artificial Intelligence"
  from 4% to 30% from one employer's company blurb, which the model had rightly not read as a
  requirement. Skill shares therefore stay conservative lower bounds.
Further known limits:
- **Demand ≠ difficulty.** There is no candidate-supply data. "Hard to fill" really means "high
  demand pressure". The rubric cut-offs are reasoned, not calibrated.
- **One source, partial text.** Adzuna coverage varies by country and sector. If descriptions
  are truncated snippets, skill shares understate reality.
- **Relevance errors.**
  - Titles are judged without the full description, so a generic title can be misjudged.
  - If the relevance LLM fails, titles are *kept* (fail-open), which can inflate counts. A
    warning says so.
- **Pay-period guesses.** An unstated period is inferred from magnitude. A part-time annual
  figure can be mistaken for monthly pay.
- **Found late (fixed 2026-12-14):** "0% remote" was tagged High with 3 of 83 postings
  stating a work mode (the tag now depends on how many state one); a jobs API failing every
  search produced a "0 postings" brief (the run now stops with the reason). Non-English place
  names are still unchecked live.
- **Wording vs digits.** The grounding check catches invented figures and fraction words ("a
  third", "one in four" must be within 5 points of a computed share), but not vague claims
  ("most employers").
- **Throughput.** Free-tier Groq allows 8K tokens/min per model. Small batches spill over to
  the fallback providers, and caches make repeat runs fast, but a first run on several hundred
  postings still takes minutes. A run time limit (300 s of active work, pauses excluded) stops
  the wait: postings not yet analysed are counted in the run notes and the brief falls back to
  the verified template wording.

## What's next

1. **Calibrate.** Tune the outlook cut-offs and salary bands on many real runs, and raise
   extraction recall (the weakest eval suite) with a stronger extraction model when the free
   tier allows.
2. **Fetch full descriptions** where the terms allow, to improve skill recall.
3. **Add a second data source** to cross-check volume and pay.
4. **Add supply-side signals** so "Hard to fill" measures more than demand.
5. **Embeddings-based skill clustering** instead of an alias table plus an LLM pass.
6. **Grow the labelled eval sets** (63 cases today) and run them on a schedule.
