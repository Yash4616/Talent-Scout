# Talent Market Scout: design write-up

## Architecture

One flat LangGraph `StateGraph` (24 nodes). Every decision is a conditional edge in
`graph/routing.py`, including the two required ones: *request clear?* and *enough relevant
postings?* (proceed, broaden up to twice, or continue and say so).

**The LLM decides and extracts; Python counts.** The model parses the request, plans title
variants, decides on searches, judges relevance, extracts skills with verbatim quotes and phrases
the brief. Every statistic, confidence tag and the outlook label is computed in `analysis/`; a
grounding validator rejects any draft citing an uncomputed number (one retry, then a template).

- **State:** one `TypedDict` of Pydantic values, with reducers where parallel workers write.
  Postings live in typed state, not `messages`; clients and caches come through the runtime
  `context`, so tests swap in fakes.
- **Fetch:** each round runs the approved variants as one parallel tool batch; the model, bound
  to `search_jobs`, then always sees one-line results and decides whether to search other
  phrases or further pages, or stop (≤10 calls per round, within the run time limit).
- **Analysis:** `Send` fans out over token-budgeted batches across three providers. Above 120
  relevant postings a reproducible random sample of 120 is read in depth; counts and structured
  pay use every posting. `ANALYSIS_SAMPLE_SIZE=0` reads and batches every relevant posting.

## Human-in-the-loop

Two pauses, each an `interrupt()` in a node with no side effects before it, since LangGraph
re-runs the node on resume.

1. **`clarify`:** code always asks about a missing or unsupported location, never about
   seniority or currency; the model judges the rest. A vague answer gets one follow-up, then a
   recorded default. A request with no role stops before any search.
2. **`review_plan`** (optional, remembered per user): approve, cancel or edit; a rejected
   edit (Pydantic-validated) returns to the pause with the error.

`Command(resume=...)` resumes the same `thread_id`; `SqliteSaver` survives restarts, and a
`Store` keeps preferences across threads.

## Failure modes (measured)

Live evals (2026-12-14, prompt .15, `docs/eval_results.md`): 62 of the original 63 cases pass as
pytest tests. Records also show a clarity miss (an unneeded role question for "Head of
Growth"), one end-to-end brief accepted only on retry (a 7-sentence summary was rejected first)
and one dropped work-mode quote (e5). Held-out cases: 8 of 12 tests pass; every title passes,
but no held-out posting had every skill found.

- **Demand is not difficulty.** With no supply data, "Hard to fill" means high demand pressure;
  the cut-offs are reasoned, not calibrated.
- **Partial text.** Adzuna returns 500 characters per posting, so skill shares are lower bounds.
- **Relevance** is judged on titles alone.
- **Pay periods** left unstated are inferred from magnitude.
- **Grounding** catches invented figures, not vague claims ("most").
- **Free tiers** allow 8K tokens/min per model. A 300 s active-time limit stops waiting, counts
  what was skipped and uses the verified template.
- **Unfilterable requests.** A requested work mode or other detail is noted, not applied.

## What's next

1. Calibrate the outlook cut-offs; raise extraction recall with a stronger model.
2. Full descriptions. Adzuna's API gives only snippets (full text is a separately licensed
   product), and following its redirect links is excluded by its terms. Compliant routes: a
   second source (TheirStack's free tier; official APIs such as USAJobs, Sweden's JobTech and
   Norway's NAV; Reed for the UK) or public ATS boards (Greenhouse, Lever, Ashby) matched by
   employer.
3. Supply-side signals, so "Hard to fill" measures more than demand.
4. Larger labelled eval sets, run on a schedule.
