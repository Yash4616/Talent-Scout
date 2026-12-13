# Live prompt eval results

Generated 2026-12-13 15:06 by `pytest tests/evals -m llm`. Prompt version `2026-12-13.1`.
Models: reasoning `openai/gpt-oss-120b`, extraction `openai/gpt-oss-20b`, structured method `function_calling`, fallbacks: nvidia/nemotron-3-ultra-550b-a55b:free, nvidia/nemotron-3.5-lightning-30b-a3b.

Single run, so rates carry sampling noise; small suites (n<20) are indicative only.

| Suite | Passed | Total | Rate |
|---|---|---|---|
| skills: variant merged | 10 | 10 | 100% |
| skills: distinct skill kept apart | 2 | 2 | 100% |

## Misses

None.

## All cases

| Suite | Case | Result | Detail |
|---|---|---|---|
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
| skills: distinct skill kept apart | MySQL Workbench | pass | got='MySQL Workbench' must not be ['SQL'] |
