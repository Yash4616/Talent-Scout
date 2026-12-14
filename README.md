# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph + LangChain**. It turns a hiring request like
*"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many relevant jobs
are open, what they pay, which skills employers ask for, and how hard the role will be to hire.
Every number traces back to real Adzuna job postings.

- **Live demo:** https://talent-scout-iahzkc8byqpfhrmxaxucyw.streamlit.app/
- **Demo video:** (link to be added)

> **Status (2026-12-14):** the offline suite (274 tests) passes, and the agent has been run
> live end to end against Adzuna and Groq. A fresh (uncached) "Registered Nurse, Texas" run,
> 355 relevant postings, took 3.5 minutes; the same market took about 6 minutes before
> in-depth reading was capped at a sample of 120 (see Speed and caching). Phase 0 checks are recorded in
> [docs/phase0_model_probe.md](docs/phase0_model_probe.md). The live prompt evals were run
> on 2026-12-14: 59 of 63 cases passed on prompt .14 and 62 of 63 on .15, plus 8 of 12
> held-out cases (all titles; no held-out posting had every skill found), see
> [docs/eval_results.md](docs/eval_results.md). Prompt .16 changed only the fetch and brief
> prompts and has not been re-evaluated live. Values marked *PROVISIONAL* in
> `src/talent_scout/config.py` (the outlook cut-offs) are not yet calibrated.

**Deliverables in this repo:**
- Write-up: [WRITEUP.md](WRITEUP.md) (architecture, human-in-the-loop, failure modes, what's next)
- Sample runs: [samples/data_analyst_bangalore](samples/data_analyst_bangalore) (clear request,
  no pause) and [samples/engineer_texas](samples/engineer_texas) (ambiguous request, clarifying
  pause). Each has `brief.json`, `brief.md`, `questions.md` and the evidence in `postings.jsonl`.
  Both were generated on prompt .15, before the second requirements pass (the model's fetch
  decision in every round, "relevant" vs "analysed" wording, "Questions asked: none"), and have
  not been regenerated since
- Demo script: [docs/DEMO.md](docs/DEMO.md); review log: [docs/AUDIT_2026-12-13.md](docs/AUDIT_2026-12-13.md)

## How it works

**Design principle: the LLM decides and extracts; Python counts.**
- The model interprets the request, asks clarifying questions, plans and drives the searches,
  judges title relevance, extracts skills with verbatim quotes, and writes the narrative.
- Every statistic is computed in code from posting-level records.
- A validator rejects any number in the brief's text that doesn't match a computed value.

```text
load_prefs → intake → assess_clarity ──clear──────────────────────────► resolve_request
                          │ ambiguous (≤2 rounds)                              │
                          ▼                                                    ▼
                  clarify ⏸ interrupt → incorporate_answers ─┘      plan_search → review_plan ⏸ (optional)
                  (still vague after 2 rounds → assume_defaults, recorded)         │
                                                                                   ▼
            ┌──────────── fetch_agent ⇄ run_tools (@tool search_jobs, parallel, ≤10 calls/round)
            │   turn 1: the approved variants (code) · turn 2 always: the model searches more or stops
            │                                   ▼
            │              process_postings (dedupe → location check → title relevance)
            │                    │ enough relevant?  no, broadened < 2 → broaden_search ─┘
            │                    │ yes, or retries used up
            │                    ▼
            │   prepare_analysis ──Send×N──► analyse_batch (parallel) ──► canonicalize_skills
            │                    ▼
            │   compute_stats → build_insights → write_brief → validate_brief
            │                                         ▲   fail & tries left ┘ │ fail ×2 → template_brief
            │                                         └────────────────────────┘ ok → finalize → save_prefs
```

The full auto-generated graph is in [docs/graph.mmd](docs/graph.mmd)
(`uv run python scripts/export_graph.py`).

| Stage | Nodes | What happens |
|---|---|---|
| Memory | `load_prefs`, `save_prefs` | LangGraph `Store` keyed by user id. Remembers currency and the plan-review toggle across runs and threads |
| Intake + HITL #1 | `intake`, `assess_clarity`, `clarify`, `incorporate_answers`, `assume_defaults` | The LLM parses the request. Code-enforced rules plus LLM judgement decide if it's ambiguous. `interrupt()` asks 1–3 questions with options. A vague answer gets one follow-up, then a recorded assumption |
| Resolve | `resolve_request` | Pure code: Adzuna country, `where`, currency. Unsupported countries stop the run rather than produce an invented brief |
| Plan + HITL #2 | `plan_search`, `review_plan` | The LLM drafts title variants; location comes from code. The user can approve, edit (validated by Pydantic) or cancel |
| Fetch | `fetch_agent`, `run_tools`, `fetch_direct` | Each round opens by searching every approved title variant in parallel (title-only search, so results are precise). The model, bound to `search_jobs`, then always gets a turn: it sees one-line results and decides whether to search other phrases or further pages, or to stop. After its own searches the round ends without another model turn once the target is reached or searches stop adding postings. Postings go into typed state; the model sees one-line summaries |
| Gate | `process_postings`, `broaden_search` | Only *relevant* postings count toward "enough". Internships are excluded in code unless one was asked for, including their names in the other languages of Adzuna's countries (Praktikum, Werkstudent, stagiaire, prácticas...). Titles containing the requested role are accepted in code unless they carry a warning word (trainee, manager, trainer, course...). Every other title is judged by the LLM in batches of 30, and titles the model skips are asked again once. A seniority or work mode the user never stated is cleared in code before the search is planned. Broadening runs at most twice and each level strictly widens the search (level 1 adds synonyms and searches descriptions as well as titles) |
| Analysis | `prepare_analysis`, `analyse_batch` (via `Send`), `canonicalize_skills`, `compute_stats`, `build_insights` | Batches are sized by token budget and run in parallel. Each extracted fact must quote the posting verbatim. Statistics are deterministic |
| Brief | `write_brief`, `validate_brief`, `template_brief`, `finalize` | Pydantic structured output, then a grounding validator. It retries with error feedback, then falls back to a template that is correct by construction |

The state schema is documented field by field in
[src/talent_scout/graph/state.py](src/talent_scout/graph/state.py). All routing logic lives in
[src/talent_scout/graph/routing.py](src/talent_scout/graph/routing.py).

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Yash4616/Talent-Scout.git && cd Talent-Scout
uv sync
cp .env.example .env    # fill in ADZUNA_APP_ID, ADZUNA_APP_KEY, GROQ_API_KEY
uv run pytest -q        # offline tests, no keys needed
```

Live prompt evals call the real models, so they are excluded from the default run:

```bash
uv run pytest tests/evals -m llm -v   # needs GROQ_API_KEY; writes docs/eval_results.md
```

They cover the ask-or-skip clarity decision (16 requests + 2 follow-up answers), title
relevance (25 titles), per-posting extraction (5 postings with soft-skill, degree and
"competitive salary" traps), skill-name merging (12 names) and two whole-graph runs on a
fixed postings pool that record whether the brief passed validation on its first attempt.
Labels follow the written policy in the prompts; debatable cases were left out rather than
guessed.

Keys:
- **Adzuna:** free, from [developer.adzuna.com](https://developer.adzuna.com/).
- **Groq:** free, from [console.groq.com](https://console.groq.com/keys).
- **OpenRouter / NVIDIA NIM (optional):** fallbacks used when Groq rate-limits or returns
  malformed output. Set `OPENROUTER_MODEL` / `NVIDIA_MODEL` as well.

## Run

```bash
uv run talent-scout "Data Analyst, Bangalore"                  # CLI; pauses are answered in the terminal
uv run talent-scout "Engineer, Texas" --no-review-plan
uv run streamlit run app/streamlit_app.py                      # web UI
uv run python scripts/run_sample.py clear                      # regenerate samples/
uv run python scripts/run_sample.py ambiguous
```

Each run writes these files to `runs/<request>_<thread>/`:
- `brief.json`
- `brief.md`
- `questions.md` (the questions asked and the answers given)
- `postings.jsonl`: the evidence, with each relevant posting's id, URL, normalised salary and
  extracted skills.

In the web UI the thread id is kept in the URL, so refreshing the page mid-pause resumes the
run from the SQLite checkpoint. While the agent works, the status line names the step in progress
and its elapsed time (the graph runs in a worker thread), and a submitted form is replaced by a
one-line summary of what was sent.

## Accuracy safeguards

1. **Evidence-checked extraction.** Every skill, work-mode claim and salary quote the LLM
   extracts must appear verbatim in the posting text. Anything else is dropped, and the drops
   are counted in the run notes.
2. **Disclosed pay only.** Adzuna's `salary_is_predicted` estimates are excluded from the pay
   figures, because they are not what employers disclosed. Hourly, daily, weekly and monthly
   pay is annualised (×2080, ×260, ×52, ×12), and each conversion is counted. Implausible values
   are rejected, and Tukey fences remove outliers.
3. **Skills counted once per posting.** An alias table merges common variants (Postgres →
   PostgreSQL), and one LLM pass handles the rest.
4. **Grounded narrative.** The brief writer only sees computed facts. Numbers in its text are
   parsed (including `42%`, `120k`, `6.5L`) and must match a computed value within rounding:
   each insight's sentence only against that insight's own figures, percentages only against
   shares and counts only against counts. Definitional numbers ("95% CI", "25th-75th
   percentile", "last 7 days", "within 50 km") pass only in that wording, and an amount in
   another currency is rejected. Counts, confidence tags and salary bands are copied from code
   into the final brief, never from the model.
5. **Claims tied to quotes.** An extracted skill must be named in its own quote ("BI tools"
   does not support "Power BI"), and a work mode needs its keyword in the quote (English, plus
   the common German, French, Spanish, Italian, Dutch, Polish and Portuguese words such as
   "Homeoffice", "télétravail", "teletrabajo", "presencial"). Skills that
   restate the role ("Data Analysis" for a Data Analyst) or appear in fewer than 3 postings
   are not reported, and a skill share needs 5 mentions for Medium confidence, 15 for High.
6. **No verdict without data.** Below 30 relevant postings the hiring outlook is marked "not
   enough data to judge" (the JSON keeps the rubric label with `sufficient_data: false`).
7. **Typed failure paths.** Each failure has its own outcome and is reported in the run notes:

   | Failure | What happens |
   |---|---|
   | LLM returns malformed output | Retried once with the error fed back, then the next provider is tried |
   | Adzuna returns 429, times out or errors | Backoff that honours `Retry-After`; pages already fetched are kept. A search that still fails is listed in the run notes ("1 of 4 searches failed ...") |
   | Every Adzuna search fails (rejected keys, outage) | The run stops with the reason and no brief. Broadening would only repeat the failing calls, and a brief built from zero postings would read as a market with no jobs |
   | A batch fails | It is split in half and retried, then reported |
   | The model doesn't call the search tool, or is down | The plan's searches already ran at the start of the round; the run continues with them |
   | A provider keeps failing (quota used up, outage) | Its circuit breaker opens for 90 s and calls go straight to the next provider |
   | The brief fails validation | Retried, then the deterministic template is used |
   | The run is cut off mid-step (crash, page refresh while working) | Reported as incomplete; "Continue the run" (or `--thread ID` in the CLI) carries on from the last checkpoint |

## Speed and caching

A run makes a few dozen LLM calls and up to ~20 job searches on free tiers, so latency is
mostly waiting on rate limits. What keeps it fast:

| Technique | Where | Effect |
|---|---|---|
| Plan-then-execute fetch | `fetch.plan_searches` | The approved variants are searched by code in one parallel batch, instead of one model turn per search; the model then takes one decision turn over the results |
| Title-only search | `AdzunaClient.search(title_only=True)` | Measured for Data Analyst, Delhi: 17 on-role postings instead of 47 mixed ones, so far fewer titles need an LLM relevance check |
| Redundant variants pruned | `plan.prune_redundant_variants` | "data reporting analyst" is dropped when "data analyst" is searched: a title search already finds it |
| Early end of a fetch round | `routing.route_after_tools` | The model always decides once after the planned searches (a short turn over one-line results); after its own searches, no extra model turn once the target is reached or searches stop adding postings |
| Small parallel analysis batches with spill-over | `analysis.make_batches`, `LLMRouter` | Batches fit inside one model's per-minute token budget; when a model's budget is full, the batch goes to the next provider after 3 s instead of queueing |
| Low reasoning effort for bulk calls | `EXTRACTION_REASONING_EFFORT=low` | gpt-oss spends fewer hidden reasoning tokens on extraction and relevance |
| Shared limits | `session.build_app` | One router and one jobs client per process, so token budgets, circuit breakers and caches cover every run and every UI user |
| Caches (SQLite, `data/cache`) | Adzuna pages (6 h); per-posting extractions, keyed by the posting text and a hash of the extraction prompt; structured LLM answers (24 h, keyed by schema, model chain and the full messages). Changing one prompt invalidates only that prompt's answers | Re-running a request, e.g. in a demo, reuses earlier work. Evals run uncached |
| Time by stage | `infra/timing.py` | Measured from LangGraph task events and shown in the run notes and the UI. Saved per run, so it covers the whole run across pauses and restarts; time waiting for the user is excluded |
| In-depth reading of a sample | `analysis.sample_postings`, `ANALYSIS_SAMPLE_SIZE` (120) | Reading postings is the slow step (about 1.2 s each on the free tiers). Above 120 relevant postings, a random sample of 120 is read for skills, work mode and pay stated only in the text; at 120 the 95% interval of any share is within ±9 points. The sample is drawn by a hash of the posting id, so a re-run picks the same postings and reuses their cached readings. Counts, employers, freshness and the jobs API's salary fields still use every relevant posting. Registered Nurse, Texas (355 relevant): about 6 minutes before, 3.5 minutes after, 142 s of it reading |
| Run time limit | `RUN_TIME_LIMIT_S` (300 s of active time) | Past the limit, batches not yet started are skipped and counted in the run notes, token-budget waits stop, and the brief uses the verified template. Time waiting for the user does not count; 0 turns the limit off |

## Thresholds

All thresholds live in `config.py` (`Thresholds`).

| Decision | Rule | Why |
|---|---|---|
| Enough postings | ≥ 30 *relevant* postings | The same floor as High-confidence salary. Below it, medians and shares are unstable |
| Confidence: shares (skills, remote, disclosure) | High: n ≥ 40 and Wilson 95% CI half-width ≤ 10pp. Medium: n ≥ 15 and ≤ 20pp. Otherwise Low | Ties the tag to statistical precision, not sample size alone. A rare skill measured on 200 postings can be High |
| Confidence: salary median | High: ≥ 30 salaries and bootstrap CI within ±10% of the median. Medium: ≥ 10 and ±25%. Capped at Medium if > 30% were converted from hourly or monthly pay | Converted pay carries assumptions (hours per year) |
| Confidence: demand | High if at least 30 relevant postings were found without broadening. Medium if that needed broadening. Low if still below 30 | Broadening means local demand is thin |
| Hiring outlook | Points rubric: posting volume per week, employer breadth, freshness, seniority, broadening. *PROVISIONAL cut-offs* | See the limitations below |
| Salary band shown | Only with ≥ 5 disclosed salaries | Fewer is anecdote, not a band |
| Confidence: work-mode share | As for shares, but Low when fewer than 15 postings state a work mode, and at most Medium while fewer than half state one | Most 500-character snippets never mention work mode; a silent posting is not an on-site one, so "0% remote" over 83 postings of which 3 say anything is not a finding |
| Freshness share | Share of postings from the last 30 days that were posted in the last 7. Skipped when the search window is 7 days or less | A widened 60-day search would otherwise make the market look staler |
| Market-size estimate | Adzuna's total for the search, scaled by the relevance rate seen in the sample. Shown only when every search that returned postings shared one area, radius and window | Totals from different scopes can't be combined honestly |

## Configuration

- **Model ids** (`PRIMARY_MODEL`, `EXTRACTION_MODEL`, `OPENROUTER_MODEL`, `NVIDIA_MODEL`) and
  the structured-output method are set in `.env`.
- **Run time limit:** `RUN_TIME_LIMIT_S` in `.env` (default 300 seconds of active time; 0 turns
  it off).
- **In-depth sample size:** `ANALYSIS_SAMPLE_SIZE` in `.env` (default 120; 0 reads every relevant
  posting, which is slower on the free tiers).
- **Phase 0 model check:** `scripts/probe_models.py` tests which models actually support tool
  calling and structured output on each provider. Run it before choosing.
- **Adzuna response check:** `scripts/probe_adzuna.py` saves real Adzuna responses as fixtures
  and prints the field semantics the parser relies on.

## Project layout

```
src/talent_scout/
  graph/         state.py · context.py · routing.py · builder.py · nodes/{intake,plan,fetch,process,analysis,brief}.py
  analysis/      deterministic: salary, skills, dedupe, confidence, outlook, grounding, aggregate, insights
  schemas/       Pydantic contracts (LLM-facing ones are marked)
  prompts/       versioned prompts (PROMPT_VERSION is stamped into every brief)
  llm/router.py  provider fallback chain + robust structured output
  tools/adzuna.py  HTTP client + @tool search_jobs
  session.py · cli.py
app/streamlit_app.py
tests/           unit/ (analysis, client, router) · graph/ (end-to-end with scripted LLM) · fakes.py
```

## Known limitations

- **No supply data.** Postings measure employer demand only. The hiring outlook is a
  demand-pressure proxy, and its cut-offs are provisional and uncalibrated.
- **One source.** All data comes from Adzuna's index, which has its own coverage gaps across
  countries and industries. "Total available" is Adzuna's count before relevance filtering.
- **Truncated descriptions.** Adzuna returns at most 500 characters of each description
  (checked in Phase 0), so skills mentioned only further down the full ad are missed. Skill
  shares are lower bounds.
- **Sampled reading in large markets.** Above 120 relevant postings, skills and work mode come
  from a random sample of 120, so small shares carry wider intervals (the confidence tags use the
  sample's size). Pay written only in the text of a posting outside the sample is not read: in
  the Engineer, Texas sample that cost 4 of 55 pay figures (disclosure 21% instead of 23%; median
  unchanged at USD 169,000).
- **Pay-period inference.** When a posting doesn't state the period, it is inferred from
  magnitude. A low part-time annual salary can be mistaken for monthly pay.
- **FX.** Currency conversion uses a single ECB reference rate on the run date.
- **No work-mode or free-text filters.** Adzuna cannot filter by work mode, so a requested
  work mode (and any other stated detail, such as "fintech experience") is recorded in the run
  notes and not applied; the work-mode finding shows how many postings state each mode.
- **Other languages.** Work-mode and internship words cover the main languages of Adzuna's
  countries, and the plan prompt asks for the titles employers in that country use. Place names
  are passed to Adzuna as the model writes them ("Munich", region "Bavaria"); that spelling has
  not been checked live outside English-speaking countries. If the region name does not match
  Adzuna's labels, the location check switches itself off and says so.
- **Free-tier limits.** Groq's free tier allows 8,000 tokens per minute per model (from its
  response headers). Analysing hundreds of postings is slow unless fallback providers are
  configured; caches make re-runs cheap.
- **Grounding checks numbers and common fraction words.** Digits must match a computed stat,
  and words such as "a third" or "one in four" must be within 5 points of a computed share.
  Looser wording ("most", "many") is not checked.

## Security

Keys live only in `.env` (git-ignored) or Streamlit secrets. `.env.example` lists the variable
names without values. Checkpoints use an explicit deserialisation allowlist of the project's
own types.
