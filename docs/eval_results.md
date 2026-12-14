# Live prompt eval results

Generated 2026-12-14 10:28 by `pytest tests/evals -m llm`. Prompt version `2026-12-14.14`.
Models: reasoning `openai/gpt-oss-120b`, extraction `openai/gpt-oss-20b`, structured method `function_calling`, fallbacks: nvidia/nemotron-3-ultra-550b-a55b:free, nvidia/nemotron-3.5-lightning-30b-a3b.

Single run, so rates carry sampling noise; small suites (n<20) are indicative only.

| Suite | Passed | Total | Rate |
|---|---|---|---|
| clarity: ask-or-skip decision | 16 | 16 | 100% |
| intake: country parsed | 16 | 16 | 100% |
| clarity: follow-up policy | 2 | 2 | 100% |
| e2e: clear request not paused | 1 | 1 | 100% |
| e2e: run finished with a brief | 2 | 2 | 100% |
| e2e: brief valid on first LLM attempt | 2 | 2 | 100% |
| e2e: brief LLM-written (not template) | 2 | 2 | 100% |
| e2e: no failed analysis batches | 1 | 2 | 50% |
| e2e: evidence drops (info) | 2 | 2 | 100% |
| e2e: warnings (info) | 2 | 2 | 100% |
| e2e: ambiguous request paused for the role | 1 | 1 | 100% |
| extraction: posting returned | 5 | 5 | 100% |
| extraction: evidence quoted verbatim | 4 | 5 | 80% |
| extraction: expected skills found | 2 | 5 | 40% |
| extraction: no soft skills/degrees | 5 | 5 | 100% |
| extraction: work mode | 5 | 5 | 100% |
| extraction: pay text | 5 | 5 | 100% |
| relevance: title judgement | 24 | 25 | 96% |
| skills: variant merged | 10 | 10 | 100% |
| skills: distinct skill kept apart | 2 | 2 | 100% |

## Misses

- **e2e: no failed analysis batches / Data Analyst, Bangalore**: batch 2: 1 posting missing from the model's output
- **extraction: expected skills found / e1**: missing=['pandas'] got=['excel', 'powerbi', 'python', 'sql']
- **extraction: expected skills found / e2**: missing=['CI/CD'] got=['aws', 'go', 'kubernetes', 'terraform', 'typescript']
- **extraction: evidence quoted verbatim / e5**: 1 of 3 facts had non-verbatim evidence and would be dropped
- **extraction: expected skills found / e5**: missing=['bank reconciliation'] got=['gst', 'tally']
- **relevance: title judgement / Data Analyst [any] <- Data Analyst Intern**: got=True expected=False (Data Analyst Intern)

## All cases

| Suite | Case | Result | Detail |
|---|---|---|---|
| clarity: ask-or-skip decision | Data Analyst, Bangalore | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Data Analyst, Bangalore | pass | got=in expected=in |
| clarity: ask-or-skip decision | Data Analyst, Hyderabad | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Data Analyst, Hyderabad | pass | got=in expected=in |
| clarity: ask-or-skip decision | Senior Data Scientist, Berlin | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Senior Data Scientist, Berlin | pass | got=de expected=de |
| clarity: ask-or-skip decision | Registered Nurse, Toronto | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Registered Nurse, Toronto | pass | got=ca expected=ca |
| clarity: ask-or-skip decision | Software Engineer, London | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Software Engineer, London | pass | got=gb expected=gb |
| clarity: ask-or-skip decision | Java Developer, Austin TX | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Java Developer, Austin TX | pass | got=us expected=us |
| clarity: ask-or-skip decision | Head of Growth at a fintech, Sydney | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Head of Growth at a fintech, Sydney | pass | got=au expected=au |
| clarity: ask-or-skip decision | Accountant, Pune, show salaries in USD | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Accountant, Pune, show salaries in USD | pass | got=in expected=in |
| clarity: ask-or-skip decision | Engineer, Texas | pass | asked=['location', 'role'] expected=['location', 'role'] \| Which engineering discipline are you interested in? / Do you want job data for the entire state of Texas or a specific city? |
| intake: country parsed | Engineer, Texas | pass | got=us expected=us |
| clarity: ask-or-skip decision | Analyst, New York City | pass | asked=['role'] expected=['role'] \| Which type of analyst are you interested in? |
| intake: country parsed | Analyst, New York City | pass | got=us expected=us |
| clarity: ask-or-skip decision | Manager, Mumbai | pass | asked=['role'] expected=['role'] \| Which specific manager function are you interested in? |
| intake: country parsed | Manager, Mumbai | pass | got=in expected=in |
| clarity: ask-or-skip decision | Consultant, Singapore | pass | asked=['role'] expected=['role'] \| Which type of consultant role are you targeting? |
| intake: country parsed | Consultant, Singapore | pass | got=sg expected=sg |
| clarity: ask-or-skip decision | Truck Driver, California | pass | asked=['location'] expected=['location'] \| Do you want job data for the whole state of California or for a specific city? |
| intake: country parsed | Truck Driver, California | pass | got=us expected=us |
| clarity: ask-or-skip decision | Nurse, Springfield | pass | asked=['location'] expected=['location'] \| Which country is Springfield in? |
| intake: country parsed | Nurse, Springfield | pass | got=None expected=None |
| clarity: ask-or-skip decision | Accountant, Cambridge | pass | asked=['location'] expected=['location'] \| Which country is Cambridge in? |
| intake: country parsed | Accountant, Cambridge | pass | got=None expected=None |
| clarity: ask-or-skip decision | Python Developer | pass | asked=['location'] expected=['location'] \| Which location should I research (city, state or country)? |
| intake: country parsed | Python Developer | pass | got=None expected=None |
| clarity: follow-up policy | vague role answer is re-asked | pass | asked=['role']; re-ask role expected=True |
| clarity: follow-up policy | broad location answer is accepted | pass | asked=nothing; re-ask location expected=False |
| e2e: clear request not paused | Data Analyst, Bangalore | pass | questions: [] |
| e2e: run finished with a brief | Data Analyst, Bangalore | pass | abort=None |
| e2e: brief valid on first LLM attempt | Data Analyst, Bangalore | pass | first-attempt errors: [] |
| e2e: brief LLM-written (not template) | Data Analyst, Bangalore | pass | generation=llm, attempts=1 |
| e2e: no failed analysis batches | Data Analyst, Bangalore | FAIL | batch 2: 1 posting missing from the model's output |
| e2e: evidence drops (info) | Data Analyst, Bangalore | pass | 12 extracted facts dropped for non-verbatim evidence over 80 postings |
| e2e: warnings (info) | Data Analyst, Bangalore | pass | none |
| e2e: ambiguous request paused for the role | Engineer, Texas | pass | fields asked: ['location', 'role'] |
| e2e: run finished with a brief | Engineer, Texas | pass | abort=None |
| e2e: brief valid on first LLM attempt | Engineer, Texas | pass | first-attempt errors: [] |
| e2e: brief LLM-written (not template) | Engineer, Texas | pass | generation=llm, attempts=1 |
| e2e: no failed analysis batches | Engineer, Texas | pass | none |
| e2e: evidence drops (info) | Engineer, Texas | pass | 48 extracted facts dropped for non-verbatim evidence over 80 postings |
| e2e: warnings (info) | Engineer, Texas | pass | none |
| extraction: posting returned | e1 | pass |  |
| extraction: evidence quoted verbatim | e1 | pass | 0 of 6 facts had non-verbatim evidence and would be dropped |
| extraction: expected skills found | e1 | FAIL | missing=['pandas'] got=['excel', 'powerbi', 'python', 'sql'] |
| extraction: no soft skills/degrees | e1 | pass | forbidden=[] |
| extraction: work mode | e1 | pass | got=hybrid evidence='hybrid role' |
| extraction: pay text | e1 | pass | got='₹8-12 LPA' period=year |
| extraction: posting returned | e2 | pass |  |
| extraction: evidence quoted verbatim | e2 | pass | 0 of 7 facts had non-verbatim evidence and would be dropped |
| extraction: expected skills found | e2 | FAIL | missing=['CI/CD'] got=['aws', 'go', 'kubernetes', 'terraform', 'typescript'] |
| extraction: no soft skills/degrees | e2 | pass | forbidden=[] |
| extraction: work mode | e2 | pass | got=remote evidence='Fully remote' |
| extraction: pay text | e2 | pass | got='$130,000 - $160,000 per year' period=year |
| extraction: posting returned | e3 | pass |  |
| extraction: evidence quoted verbatim | e3 | pass | 0 of 6 facts had non-verbatim evidence and would be dropped |
| extraction: expected skills found | e3 | pass | missing=[] got=['acls', 'bls', 'epic', 'rnlicense'] |
| extraction: no soft skills/degrees | e3 | pass | forbidden=[] |
| extraction: work mode | e3 | pass | got=onsite evidence='on-site' |
| extraction: pay text | e3 | pass | got='$45/hour' period=hour |
| extraction: posting returned | e4 | pass |  |
| extraction: evidence quoted verbatim | e4 | pass | 0 of 0 facts had non-verbatim evidence and would be dropped |
| extraction: expected skills found | e4 | pass | missing=[] got=[] |
| extraction: no soft skills/degrees | e4 | pass | forbidden=[] |
| extraction: work mode | e4 | pass | got=unknown evidence=None |
| extraction: pay text | e4 | pass | got=None period=unknown |
| extraction: posting returned | e5 | pass |  |
| extraction: evidence quoted verbatim | e5 | FAIL | 1 of 3 facts had non-verbatim evidence and would be dropped |
| extraction: expected skills found | e5 | FAIL | missing=['bank reconciliation'] got=['gst', 'tally'] |
| extraction: no soft skills/degrees | e5 | pass | forbidden=[] |
| extraction: work mode | e5 | pass | got=unknown evidence=None |
| extraction: pay text | e5 | pass | got=None period=unknown |
| relevance: title judgement | Data Analyst [any] <- Senior Data Analyst | pass | got=True expected=True (Senior Data Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst II | pass | got=True expected=True (Data Analyst II) |
| relevance: title judgement | Data Analyst [any] <- Healthcare Data Analyst | pass | got=True expected=True (Healthcare Data Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst - Marketing | pass | got=True expected=True (Data Analyst - Marketing) |
| relevance: title judgement | Data Analyst [any] <- Data Entry Operator | pass | got=False expected=False (Data Entry Operator) |
| relevance: title judgement | Data Analyst [any] <- Data Engineer | pass | got=False expected=False (Data Engineer) |
| relevance: title judgement | Data Analyst [any] <- Data Scientist | pass | got=False expected=False (Data Scientist) |
| relevance: title judgement | Data Analyst [any] <- Financial Analyst | pass | got=False expected=False (Financial Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst Intern | FAIL | got=True expected=False (Data Analyst Intern) |
| relevance: title judgement | Software Engineer [any] <- Backend Software Engineer | pass | got=True expected=True (matches role) |
| relevance: title judgement | Software Engineer [any] <- Software Development Engineer II | pass | got=True expected=True (matches role) |
| relevance: title judgement | Software Engineer [any] <- Senior Software Engineer - Payments | pass | got=True expected=True (matches role) |
| relevance: title judgement | Software Engineer [any] <- Civil Engineer | pass | got=False expected=False (different occupation) |
| relevance: title judgement | Software Engineer [any] <- Mechanical Design Engineer | pass | got=False expected=False (different occupation) |
| relevance: title judgement | Software Engineer [any] <- Engineering Manager | pass | got=False expected=False (manager role not requested) |
| relevance: title judgement | Registered Nurse [any] <- RN - ICU | pass | got=True expected=True (RN title) |
| relevance: title judgement | Registered Nurse [any] <- Registered Nurse - Med/Surg | pass | got=True expected=True (Registered Nurse) |
| relevance: title judgement | Registered Nurse [any] <- Travel Registered Nurse | pass | got=True expected=True (Travel RN) |
| relevance: title judgement | Registered Nurse [any] <- Certified Nursing Assistant | pass | got=False expected=False (CNA not RN) |
| relevance: title judgement | Registered Nurse [any] <- Licensed Practical Nurse | pass | got=False expected=False (LPN not RN) |
| relevance: title judgement | Registered Nurse [any] <- Nurse Practitioner | pass | got=False expected=False (NP not RN) |
| relevance: title judgement | Data Analyst [senior] <- Senior Data Analyst | pass | got=True expected=True (Senior level) |
| relevance: title judgement | Data Analyst [senior] <- Data Analyst | pass | got=True expected=True (No level specified) |
| relevance: title judgement | Data Analyst [senior] <- Junior Data Analyst | pass | got=False expected=False (Junior level) |
| relevance: title judgement | Data Analyst [senior] <- Graduate Data Analyst | pass | got=False expected=False (Graduate level) |
| skills: variant merged | Postgres 14 | pass | got='PostgreSQL' accepted=['PostgreSQL'] |
| skills: variant merged | ReactJS 18 | pass | got='React' accepted=['React'] |
| skills: variant merged | Python3.10 | pass | got='Python' accepted=['Python'] |
| skills: variant merged | MS-Excel 2019 | pass | got='Excel' accepted=['Excel'] |
| skills: variant merged | Node JS v18 | pass | got='Node.js' accepted=['Node.js'] |
| skills: variant merged | Microsoft Power Automate | pass | got='Power Automate' accepted=['Power Automate'] |
| skills: variant merged | Tensor Flow | pass | got='TensorFlow' accepted=['TensorFlow'] |
| skills: variant merged | scikit learn | pass | got='scikit-learn' accepted=['scikit-learn'] |
| skills: variant merged | MS Power BI Desktop | pass | got='Power BI' accepted=['Power BI', 'Power BI Desktop'] |
| skills: variant merged | Amazon Web Services (AWS) | pass | got='AWS' accepted=['AWS'] |
| skills: distinct skill kept apart | pandas library | pass | got='pandas' must not be ['Python'] |
| skills: distinct skill kept apart | MySQL Workbench | pass | got='MySQL' must not be ['SQL'] |
