# Talent Market Scout: design write-up

## Architecture

One flat LangGraph `StateGraph` (24 nodes). Every decision is a conditional edge in
`graph/routing.py`, including the two required ones: *request clear?* and *enough relevant
postings?* (proceed, broaden at most twice, or continue and say so).

**The LLM decides and extracts; Python counts.** The model parses the request, plans title
variants, drives the `search_jobs` tool, judges title relevance, extracts skills with a verbatim
quote, and phrases the brief. It never produces a statistic: medians, shares, confidence tags
and the outlook label are computed in `analysis/`, and a grounding validator rejects any draft
whose text cites a number that was not computed (retry with the errors, then a template).

- **State:** one `TypedDict` of Pydantic values with explicit reducers where parallel workers
  write. Postings live in typed state, not in `messages`. The LLM router, jobs client, caches
  and clock come through the runtime `context`, so the checkpoint stays serialisable and tests
  swap in fakes.
- **Fetch:** each round opens with every approved variant searched in parallel by code (the Groq
  model made one search per turn even when asked to batch); the model then picks further
  searches or stops. Title-only search keeps results on-role; the first broaden widens it.
- **Analysis:** `Send` fans out over token-budgeted batches spread across three providers. Above
  120 relevant postings a reproducible random sample of 120 is read in depth, keeping any
  share's 95% interval within ±9 points; counts and structured pay use every posting. A large
  market went from about 6 to 3.5 minutes.

## Human-in-the-loop

Two pauses, each an `interrupt()` in a node with no side effects before it, because LangGraph
re-runs the node on resume.

1. **`clarify`:** questions are computed earlier in `assess_clarity`. Code always asks about a
   missing or unsupported location and never about seniority or currency. A vague answer gets
   one narrower follow-up; after two rounds the agent proceeds on stated defaults and records
   them as assumptions. A request with no role stops before any search.
2. **`review_plan`** (optional, remembered per user): approve, cancel or edit. Edits are
   validated by a Pydantic model; a rejected edit returns to the pause with the error.

Resume is `Command(resume=...)` on the same `thread_id`; `SqliteSaver` makes it survive restarts
and browser refreshes, and a `Store` keeps preferences across threads.

## Failure modes (measured)

Live evals (`pytest tests/evals -m llm`, prompt .14, 2026-12-14; `docs/eval_results.md`):
**59 of 63 passed**, the same four misses as on prompt .12.
- Clarity (16/16), country parsing (16/16), skill merging (12/12) and both end-to-end runs
  (LLM-written brief, valid on the first attempt) passed every case.
- Relevance 24/25: the model accepts "Data Analyst Intern"; code then excludes internships
  unless one was requested.
- Extraction is the weak suite: all expected skills found in 2 of 5 postings ("pandas" inside
  "Python (pandas)", "CI/CD", "bank reconciliation" missed), and 1 of 5 had a non-verbatim
  quote, which the check dropped.

- **Demand is not difficulty.** No candidate-supply data exists, so "Hard to fill" means high
  demand pressure; the rubric cut-offs are reasoned, not calibrated.
- **Partial text.** Adzuna returns 500 characters per posting, so skill shares are lower bounds.
  Counting a skill wherever its words appeared was tried and dropped: one employer's company
  blurb lifted "Artificial Intelligence" from 4% to 30%.
- **Relevance** is judged on titles; if that model fails, titles are kept and a warning says so.
- **Pay periods** left unstated are inferred from magnitude; a part-time annual figure can look
  monthly. In sampled markets, pay written only in the text of unsampled postings is not read.
- **Grounding** catches invented figures and fraction words, not vague claims ("most").
- **Free tiers** allow 8K tokens/min per model. A run time limit (300 s of active work) stops
  the wait, counts what was skipped and falls back to the verified template.

## What's next

1. Calibrate the outlook cut-offs on many real runs; raise extraction recall with a stronger
   model.
2. Full descriptions or a second source, where terms allow, for skill recall and cross-checks.
3. Supply-side signals, so "Hard to fill" measures more than demand.
4. Grow the labelled eval sets and run them on a schedule.
