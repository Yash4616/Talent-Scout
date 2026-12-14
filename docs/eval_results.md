# Live prompt eval results

Generated 2026-12-14 11:11 by `pytest tests/evals -m llm`. Prompt version `2026-12-14.15`.
Models: reasoning `openai/gpt-oss-120b`, extraction `openai/gpt-oss-20b`, structured method `function_calling`, fallbacks: nvidia/nemotron-3-ultra-550b-a55b:free, nvidia/nemotron-3.5-lightning-30b-a3b.

Single run, so rates carry sampling noise; small suites (n<20) are indicative only.

| Suite | Passed | Total | Rate |
|---|---|---|---|
| clarity: ask-or-skip decision | 15 | 16 | 94% |
| intake: country parsed | 16 | 16 | 100% |
| clarity: follow-up policy | 2 | 2 | 100% |
| e2e: clear request not paused | 1 | 1 | 100% |
| e2e: run finished with a brief | 2 | 2 | 100% |
| e2e: brief valid on first LLM attempt | 1 | 2 | 50% |
| e2e: brief LLM-written (not template) | 1 | 2 | 50% |
| e2e: no failed analysis batches | 2 | 2 | 100% |
| e2e: evidence drops (info) | 2 | 2 | 100% |
| e2e: warnings (info) | 2 | 2 | 100% |
| e2e: ambiguous request paused for the role | 1 | 1 | 100% |
| extraction: posting returned | 5 | 5 | 100% |
| extraction: evidence quoted verbatim | 4 | 5 | 80% |
| extraction: expected skills found | 5 | 5 | 100% |
| extraction: no soft skills/degrees | 5 | 5 | 100% |
| extraction: work mode | 5 | 5 | 100% |
| extraction: pay text | 5 | 5 | 100% |
| extraction (held-out): posting returned | 4 | 4 | 100% |
| extraction (held-out): evidence quoted verbatim | 4 | 4 | 100% |
| extraction (held-out): expected skills found | 0 | 4 | 0% |
| extraction (held-out): no soft skills/degrees | 4 | 4 | 100% |
| extraction (held-out): work mode | 4 | 4 | 100% |
| extraction (held-out): pay text | 4 | 4 | 100% |
| relevance: title judgement | 25 | 25 | 100% |
| relevance (held-out): title judgement | 8 | 8 | 100% |
| skills: variant merged | 10 | 10 | 100% |
| skills: distinct skill kept apart | 2 | 2 | 100% |

## Misses

- **clarity: ask-or-skip decision / Head of Growth at a fintech, Sydney**: asked=['role'] expected=nothing | What is the primary focus of the Head of Growth role?
- **e2e: brief valid on first LLM attempt / Engineer, Texas**: first-attempt errors: ['summary must be 2-3 sentences; it has 7']
- **e2e: brief LLM-written (not template) / Engineer, Texas**: generation=llm_after_retry, attempts=2
- **extraction: evidence quoted verbatim / e5**: 1 of 4 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: ["work_mode onsite <- 'not remote; you will work from our Pune office'"]
- **extraction (held-out): expected skills found / h1**: missing=['cycle counting', 'FIFO'] got=['5s', 'manhattanscale'] model returned=["Manhattan SCALE <- 'WMS (Manhattan SCALE)'", "5S <- 'Working knowledge of 5S'"]
- **extraction (held-out): expected skills found / h2**: missing=['CRO'] got=['croexperiments', 'googleads', 'googleanalytics', 'hubspot', 'lookerstudio', 'marketo', 'metaads', 'seo'] model returned=["Google Ads <- 'Google Ads'", "Meta Ads <- 'Meta Ads'", "GA4 <- 'GA4'", "Looker Studio <- 'Looker Studio'", "SEO <- 'SEO'", "CRO experiments <- 'CRO experiments'", "HubSpot <- 'HubSpot/Marketo'", "Marketo <- 'HubSpot/Marketo'"]
- **extraction (held-out): expected skills found / h3**: missing=['FEA'] got=['ansys', 'dfmea', 'gd&t', 'solidworks', 'teamcenter', 'windchill'] model returned=["SolidWorks <- 'SolidWorks'", "GD&T <- 'GD&T'", "ANSYS <- 'ANSYS'", "DFMEA <- 'DFMEA'", "Windchill <- 'Windchill'", "Teamcenter <- 'Teamcenter'"]
- **extraction (held-out): expected skills found / h4**: missing=['denial management', 'prior authorization'] got=['athenahealth', 'cptcodes', 'excel', 'icd10', 'pivottables', 'vlookup'] model returned=["ICD-10 <- 'ICD-10'", "CPT codes <- 'CPT codes'", "athenahealth <- 'athenahealth'", "Excel <- 'Excel (VLOOKUP, pivot tables)'"]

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
| clarity: ask-or-skip decision | Head of Growth at a fintech, Sydney | FAIL | asked=['role'] expected=nothing \| What is the primary focus of the Head of Growth role? |
| intake: country parsed | Head of Growth at a fintech, Sydney | pass | got=au expected=au |
| clarity: ask-or-skip decision | Accountant, Pune, show salaries in USD | pass | asked=nothing expected=nothing \|  |
| intake: country parsed | Accountant, Pune, show salaries in USD | pass | got=in expected=in |
| clarity: ask-or-skip decision | Engineer, Texas | pass | asked=['location', 'role'] expected=['location', 'role'] \| Which engineering discipline? / Which city or metro area in Texas? |
| intake: country parsed | Engineer, Texas | pass | got=us expected=us |
| clarity: ask-or-skip decision | Analyst, New York City | pass | asked=['role'] expected=['role'] \| Which analyst domain are you interested in? |
| intake: country parsed | Analyst, New York City | pass | got=us expected=us |
| clarity: ask-or-skip decision | Manager, Mumbai | pass | asked=['role'] expected=['role'] \| What is the primary function or domain for the Manager role? |
| intake: country parsed | Manager, Mumbai | pass | got=in expected=in |
| clarity: ask-or-skip decision | Consultant, Singapore | pass | asked=['role'] expected=['role'] \| Which consulting specialty do you want to focus on? |
| intake: country parsed | Consultant, Singapore | pass | got=sg expected=sg |
| clarity: ask-or-skip decision | Truck Driver, California | pass | asked=['location'] expected=['location'] \| Do you want market data for the entire state of California or a specific city? |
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
| e2e: no failed analysis batches | Data Analyst, Bangalore | pass | none |
| e2e: evidence drops (info) | Data Analyst, Bangalore | pass | 0 extracted facts dropped for non-verbatim evidence over 80 postings |
| e2e: warnings (info) | Data Analyst, Bangalore | pass | none |
| e2e: ambiguous request paused for the role | Engineer, Texas | pass | fields asked: ['location', 'role'] |
| e2e: run finished with a brief | Engineer, Texas | pass | abort=None |
| e2e: brief valid on first LLM attempt | Engineer, Texas | FAIL | first-attempt errors: ['summary must be 2-3 sentences; it has 7'] |
| e2e: brief LLM-written (not template) | Engineer, Texas | FAIL | generation=llm_after_retry, attempts=2 |
| e2e: no failed analysis batches | Engineer, Texas | pass | none |
| e2e: evidence drops (info) | Engineer, Texas | pass | 0 extracted facts dropped for non-verbatim evidence over 80 postings |
| e2e: warnings (info) | Engineer, Texas | pass | none |
| extraction: posting returned | e1 | pass |  |
| extraction: evidence quoted verbatim | e1 | pass | 0 of 6 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction: expected skills found | e1 | pass | missing=[] got=['excel', 'pandas', 'powerbi', 'python', 'sql'] model returned=["SQL <- 'strong SQL'", "Excel <- 'Advanced Excel'", "Power BI <- 'building dashboards in Power BI'", "Python <- 'Python ( |
| extraction: no soft skills/degrees | e1 | pass | forbidden=[] |
| extraction: work mode | e1 | pass | got=hybrid evidence='hybrid role' |
| extraction: pay text | e1 | pass | got='₹8-12 LPA' period=year |
| extraction: posting returned | e2 | pass |  |
| extraction: evidence quoted verbatim | e2 | pass | 0 of 8 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction: expected skills found | e2 | pass | missing=[] got=['aws', 'cicd', 'go', 'kubernetes', 'terraform', 'typescript'] model returned=["Go <- 'build services in Go'", "TypeScript <- 'TypeScript'", "AWS <- 'deploy on AWS'", "Kubernetes <- 'Ku |
| extraction: no soft skills/degrees | e2 | pass | forbidden=[] |
| extraction: work mode | e2 | pass | got=remote evidence='Fully remote' |
| extraction: pay text | e2 | pass | got='$130,000 - $160,000 per year' period=year |
| extraction: posting returned | e3 | pass |  |
| extraction: evidence quoted verbatim | e3 | pass | 0 of 6 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction: expected skills found | e3 | pass | missing=[] got=['acls', 'bls', 'epic', 'rnlicense'] model returned=["RN license <- 'active RN license'", "BLS <- 'BLS and ACLS certification'", "ACLS <- 'BLS and ACLS certification'", "Epic <- 'charti |
| extraction: no soft skills/degrees | e3 | pass | forbidden=[] |
| extraction: work mode | e3 | pass | got=onsite evidence='on-site' |
| extraction: pay text | e3 | pass | got='$45/hour' period=hour |
| extraction: posting returned | e4 | pass |  |
| extraction: evidence quoted verbatim | e4 | pass | 0 of 0 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction: expected skills found | e4 | pass | missing=[] got=[] model returned=[] |
| extraction: no soft skills/degrees | e4 | pass | forbidden=[] |
| extraction: work mode | e4 | pass | got=unknown evidence=None |
| extraction: pay text | e4 | pass | got=None period=unknown |
| extraction: posting returned | e5 | pass |  |
| extraction: evidence quoted verbatim | e5 | FAIL | 1 of 4 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: ["work_mode onsite <- 'not remote; you will work from our Pune office'"] |
| extraction: expected skills found | e5 | pass | missing=[] got=['bankreconciliation', 'gst', 'tally'] model returned=["Tally <- 'Day-to-day bookkeeping in Tally'", "GST <- 'GST filing'", "bank reconciliation <- 'bank reconciliation'"] |
| extraction: no soft skills/degrees | e5 | pass | forbidden=[] |
| extraction: work mode | e5 | pass | got=unknown evidence=None |
| extraction: pay text | e5 | pass | got=None period=unknown |
| extraction (held-out): posting returned | h1 | pass |  |
| extraction (held-out): evidence quoted verbatim | h1 | pass | 0 of 4 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction (held-out): expected skills found | h1 | FAIL | missing=['cycle counting', 'FIFO'] got=['5s', 'manhattanscale'] model returned=["Manhattan SCALE <- 'WMS (Manhattan SCALE)'", "5S <- 'Working knowledge of 5S'"] |
| extraction (held-out): no soft skills/degrees | h1 | pass | forbidden=[] |
| extraction (held-out): work mode | h1 | pass | got=onsite evidence='On-site role.' |
| extraction (held-out): pay text | h1 | pass | got='£32,000 per year' period=year |
| extraction (held-out): posting returned | h2 | pass |  |
| extraction (held-out): evidence quoted verbatim | h2 | pass | 0 of 10 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction (held-out): expected skills found | h2 | FAIL | missing=['CRO'] got=['croexperiments', 'googleads', 'googleanalytics', 'hubspot', 'lookerstudio', 'marketo', 'metaads', 'seo'] model returned=["Google Ads <- 'Google Ads'", "Meta Ads <- 'Meta Ads'", " |
| extraction (held-out): no soft skills/degrees | h2 | pass | forbidden=[] |
| extraction (held-out): work mode | h2 | pass | got=remote evidence='Fully remote within Germany.' |
| extraction (held-out): pay text | h2 | pass | got='EUR 55,000-65,000 per year' period=year |
| extraction (held-out): posting returned | h3 | pass |  |
| extraction (held-out): evidence quoted verbatim | h3 | pass | 0 of 7 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction (held-out): expected skills found | h3 | FAIL | missing=['FEA'] got=['ansys', 'dfmea', 'gd&t', 'solidworks', 'teamcenter', 'windchill'] model returned=["SolidWorks <- 'SolidWorks'", "GD&T <- 'GD&T'", "ANSYS <- 'ANSYS'", "DFMEA <- 'DFMEA'", "Windchi |
| extraction (held-out): no soft skills/degrees | h3 | pass | forbidden=[] |
| extraction (held-out): work mode | h3 | pass | got=hybrid evidence='Hybrid working' |
| extraction (held-out): pay text | h3 | pass | got=None period=unknown |
| extraction (held-out): posting returned | h4 | pass |  |
| extraction (held-out): evidence quoted verbatim | h4 | pass | 0 of 6 facts failed the evidence check (quote not verbatim, or it does not state the claim) and would be dropped: [] |
| extraction (held-out): expected skills found | h4 | FAIL | missing=['denial management', 'prior authorization'] got=['athenahealth', 'cptcodes', 'excel', 'icd10', 'pivottables', 'vlookup'] model returned=["ICD-10 <- 'ICD-10'", "CPT codes <- 'CPT codes'", "ath |
| extraction (held-out): no soft skills/degrees | h4 | pass | forbidden=[] |
| extraction (held-out): work mode | h4 | pass | got=onsite evidence='On-site' |
| extraction (held-out): pay text | h4 | pass | got='$22-$26 per hour' period=hour |
| relevance: title judgement | Data Analyst [any] <- Senior Data Analyst | pass | got=True expected=True (Senior Data Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst II | pass | got=True expected=True (Data Analyst II) |
| relevance: title judgement | Data Analyst [any] <- Healthcare Data Analyst | pass | got=True expected=True (Healthcare Data Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst - Marketing | pass | got=True expected=True (Data Analyst - Marketing) |
| relevance: title judgement | Data Analyst [any] <- Data Entry Operator | pass | got=False expected=False (Data Entry Operator) |
| relevance: title judgement | Data Analyst [any] <- Data Engineer | pass | got=False expected=False (Data Engineer) |
| relevance: title judgement | Data Analyst [any] <- Data Scientist | pass | got=False expected=False (Data Scientist) |
| relevance: title judgement | Data Analyst [any] <- Financial Analyst | pass | got=False expected=False (Financial Analyst) |
| relevance: title judgement | Data Analyst [any] <- Data Analyst Intern | pass | got=False expected=False (Data Analyst Intern) |
| relevance: title judgement | Software Engineer [any] <- Backend Software Engineer | pass | got=True expected=True (software engineering role) |
| relevance: title judgement | Software Engineer [any] <- Software Development Engineer II | pass | got=True expected=True (software engineer level II) |
| relevance: title judgement | Software Engineer [any] <- Senior Software Engineer - Payments | pass | got=True expected=True (senior software engineer) |
| relevance: title judgement | Software Engineer [any] <- Civil Engineer | pass | got=False expected=False (different occupation) |
| relevance: title judgement | Software Engineer [any] <- Mechanical Design Engineer | pass | got=False expected=False (different occupation) |
| relevance: title judgement | Software Engineer [any] <- Engineering Manager | pass | got=False expected=False (people manager role) |
| relevance: title judgement | Registered Nurse [any] <- RN - ICU | pass | got=True expected=True (RN role in ICU) |
| relevance: title judgement | Registered Nurse [any] <- Registered Nurse - Med/Surg | pass | got=True expected=True (Registered Nurse Med/Surg) |
| relevance: title judgement | Registered Nurse [any] <- Travel Registered Nurse | pass | got=True expected=True (Travel RN assignment) |
| relevance: title judgement | Registered Nurse [any] <- Certified Nursing Assistant | pass | got=False expected=False (CNA different role) |
| relevance: title judgement | Registered Nurse [any] <- Licensed Practical Nurse | pass | got=False expected=False (LPN different credential) |
| relevance: title judgement | Registered Nurse [any] <- Nurse Practitioner | pass | got=False expected=False (NP advanced practice role) |
| relevance: title judgement | Data Analyst [senior] <- Senior Data Analyst | pass | got=True expected=True (Matches senior level) |
| relevance: title judgement | Data Analyst [senior] <- Data Analyst | pass | got=True expected=True (No level stated, considered relevant) |
| relevance: title judgement | Data Analyst [senior] <- Junior Data Analyst | pass | got=False expected=False (Explicitly junior, not senior) |
| relevance: title judgement | Data Analyst [senior] <- Graduate Data Analyst | pass | got=False expected=False (Graduate level, not senior) |
| relevance (held-out): title judgement | Supply Chain Analyst [any] <- Supply Chain Analyst II | pass | got=True expected=True (Analyst role with grade II) |
| relevance (held-out): title judgement | Supply Chain Analyst [any] <- Senior Supply Chain Analyst - Logistics | pass | got=True expected=True (Analyst role with senior qualifier) |
| relevance (held-out): title judgement | Supply Chain Analyst [any] <- Supply Chain Analyst Trainee | pass | got=False expected=False (Trainee title, not analyst) |
| relevance (held-out): title judgement | Supply Chain Analyst [any] <- Supply Chain Graduate Programme 2027 | pass | got=False expected=False (Graduate scheme, not analyst) |
| relevance (held-out): title judgement | Software Developer [any] <- Java Software Developer | pass | got=True expected=True (Software Developer role) |
| relevance (held-out): title judgement | Software Developer [any] <- Lead Software Developer | pass | got=True expected=True (Lead but same occupation) |
| relevance (held-out): title judgement | Software Developer [any] <- Werkstudent Softwareentwicklung (m/w/d) | pass | got=False expected=False (Working-student separate hiring market) |
| relevance (held-out): title judgement | Software Developer [any] <- Software Developer Apprentice | pass | got=False expected=False (Apprentice separate hiring market) |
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
