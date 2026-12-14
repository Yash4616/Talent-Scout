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

Live evals (`pytest tests/evals -m llm`, 2026-12-14; `docs/eval_results.md`): the original 63
cases went from 59 passed (prompt .14) to **62 passed** (prompt .15). The fixes were general: a
broader skill definition, training places in any language treated as a separate market, and
items listed in brackets after a credited skill read from the model's own quote.
- Relevance 25/25 and skill extraction 5/5 on the original cases; the one new miss is a clarity
  case (an unneeded role question), with a prompt that did not change.
- **Held-out cases** written before the fixes (four postings from warehouse, marketing,
  mechanical and medical-billing ads; eight titles) show the limit honestly: titles 8/8, but no
  held-out posting had every expected skill found (missed: cycle counting, FIFO, FEA, CRO,
  denial management, prior authorization). Skill recall from snippets is the weakest part.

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
