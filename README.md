# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph + LangChain**. It turns a hiring request like
*"Data Analyst, Bangalore"* into an evidence-backed talent market brief: how many relevant jobs
are open, what they pay, which skills employers ask for, and how hard the role will be to hire.
Every number traces back to real Adzuna job postings.

> **Status:** the offline test suite passes. The live behaviour against Adzuna and
> Groq has **not yet been verified**: Phase 0 in [docs/ROADMAP.md](docs/ROADMAP.md) is pending
> API keys, and the live prompt evals (62 hand-labelled cases) are written but not yet run.
> Values marked *PROVISIONAL* in `src/talent_scout/config.py` will be calibrated on
> real data, and this note will be updated.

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
            ┌──────────── fetch_agent ⇄ run_tools (model calls @tool search_jobs, ≤6 calls/round)
            │                 └─ no tool call / model down → fetch_direct (executes the plan)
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
| Fetch | `fetch_agent`, `run_tools`, `fetch_direct` | The model is bound to `search_jobs` and decides which phrases to search and how many results to fetch. Postings go into typed state; the model sees one-line summaries |
| Gate | `process_postings`, `broaden_search` | Only *relevant* postings count toward "enough". Broadening runs at most twice and each level strictly widens the search |
| Analysis | `prepare_analysis`, `analyse_batch` (via `Send`), `canonicalize_skills`, `compute_stats`, `build_insights` | Batches are sized by token budget and run in parallel. Each extracted fact must quote the posting verbatim. Statistics are deterministic |
| Brief | `write_brief`, `validate_brief`, `template_brief`, `finalize` | Pydantic structured output, then a grounding validator. It retries with error feedback, then falls back to a template that is correct by construction |

The state schema is documented field by field in
[src/talent_scout/graph/state.py](src/talent_scout/graph/state.py). All routing logic lives in
[src/talent_scout/graph/routing.py](src/talent_scout/graph/routing.py).

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone <this repo> && cd talent-scout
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
run from the SQLite checkpoint.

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
   parsed (including `42%`, `120k`, `6.5L`) and must match a computed value within rounding.
   Counts, confidence tags and salary bands are copied from code into the final brief, never
   from the model.
5. **Typed failure paths.** Each failure has its own outcome and is reported in the run notes:

   | Failure | What happens |
   |---|---|
   | LLM returns malformed output | Retried once with the error fed back, then the next provider is tried |
   | Adzuna returns 429, times out or errors | Backoff that honours `Retry-After`; pages already fetched are kept |
   | A batch fails | It is split in half and retried, then reported |
   | The model doesn't call the search tool | The plan is executed directly |
   | The brief fails validation | Retried, then the deterministic template is used |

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

## Configuration

- **Model ids** (`PRIMARY_MODEL`, `EXTRACTION_MODEL`, `OPENROUTER_MODEL`, `NVIDIA_MODEL`) and
  the structured-output method are set in `.env`.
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
- **Truncated descriptions (to be confirmed in Phase 0).** Adzuna descriptions may be snippets.
  If so, skills that appear only in the full ad are missed, and skill shares are lower bounds.
- **Pay-period inference.** When a posting doesn't state the period, it is inferred from
  magnitude. A low part-time annual salary can be mistaken for monthly pay.
- **FX.** Currency conversion uses a single ECB reference rate on the run date.
- **Free-tier limits.** Groq's free tier reportedly allows about 8K tokens per minute.
  Analysing hundreds of postings is slow unless fallback providers are configured; cached
  extractions make re-runs cheap.
- **Grounding checks digits, not words.** "Roughly two-thirds" in prose is not checked.

## Security

Keys live only in `.env` (git-ignored) or Streamlit secrets. `.env.example` lists the variable
names without values. Checkpoints use an explicit deserialisation allowlist of the project's
own types.
