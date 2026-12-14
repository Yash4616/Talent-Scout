"""Prompts for planning the search, the tool-calling fetch agent and title relevance."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.request import ResolvedRequest

PLAN_SYSTEM = """You plan a job-postings search for a talent-market brief.

title_variants (1-4): phrases matched against job TITLES (every word of a phrase must appear in
the title). Choose the titles employers in THIS country really use for THIS job.
- First: the requested role itself, in plain form (e.g. "data analyst").
- Then 1-3 high-volume synonyms that are the SAME job but share few words with the first,
  e.g. "data analyst" -> "business intelligence analyst", "MIS analyst" (India),
  "reporting analyst"; "software engineer" -> "software developer"; "registered nurse" ->
  "staff nurse" (UK, India). Prefer fewer, common titles over rare ones.
- Never a phrase that only adds words to another variant ("data reporting analyst" when "data
  analyst" is listed): the shorter phrase already finds those titles.
- Never adjacent but different roles: for "data analyst" NOT "data scientist", "data engineer",
  "data entry", "business analyst"; for "software engineer" NOT "application engineer" (often
  a customer-facing technical sales role) or "test engineer". The brief must describe one
  role, not a family.
- If a seniority was requested, put it in the first variant ("senior data analyst"). If none
  was requested ("Seniority requested: None"), use no level word at all ("mid", "junior",
  "senior").
- No locations, employer names, abbreviations nobody searches for, or boolean operators.
exclude_terms (0-5): title words that would mark a different occupation that shares words
  with the role ("civil", "mechanical" for a software engineer). Empty if not needed.
  Never seniority or grade words ("assistant", "associate", "executive", "manager", "lead",
  "senior", "vice president"): many employers, especially in India, use them as job grades
  ("Assistant Manager - Data Analytics" is a data analyst role).
max_days_old: 30 unless the role is niche (then 60).
target_postings: 150 for common roles, 60-100 for niche roles.
rationale: one sentence.
"""

FETCH_SYSTEM = """You gather job postings with the search_jobs tool for a talent-market brief.
The approved plan fixes the location and date window; you choose which title phrases to search
and how many results to fetch for each.

Every title variant in the plan has already been searched for you; the one-line results
follow, with the unique total so far and the target. Decide what else is worth doing:
1. If the unique total is below the target AND you know another common title for the SAME job
   that the variants would not match, search it (several such calls may go in one turn).
2. If the unique total is below the target and a search fetched fewer postings than Adzuna
   reports for it, you may search that phrase again with max_results 200 to read more pages.
3. If a search returned an ERROR, retry it once.
4. Otherwise stop. Never repeat an identical search; never search a different occupation.
When finished, reply with one short sentence summarising what you searched. Do not call tools.
"""

RELEVANCE_SYSTEM = """You check whether job titles are the requested role.
Relevant: the same occupation at any job grade (junior to executive), or with a domain, team,
tool or employer qualifier. Employers (especially in India) put grades in titles: "Assistant
Manager - Data Analytics", "Data Analytics AVP", "Executive - MIS Reporting", "Sr. Power BI
Analyst", "Lead Assistant Manager - Analytics" are all analyst roles. Judge the work the title
describes, not the grade word.
Not relevant: a different occupation that shares words ("Data Entry Operator", "Data Engineer",
"Data Scientist" for Data Analyst; "Civil Engineer" for Software Engineer); a people manager or
head of the function ("Head of Analytics", "Analytics Manager" leading a team) unless a manager
role was requested; training places, a separate hiring market: intern, trainee, apprentice,
graduate-scheme and working-student titles in any language, unless intern seniority was
requested ("seniority: any" does not request them); trainer, teacher or course adverts; titles
too vague to tell what the job is (e.g. "Associate" alone).
Seniority: if a specific seniority was requested, a title that explicitly states a clearly
different level ("Junior ..." when senior was requested) is not relevant. A title with no level
stated is relevant.
Judge every numbered title. Copy the index and the title text exactly. Keep reasons to a few
words.
"""


def plan_messages(resolved: ResolvedRequest, broaden_note: str = "") -> list[BaseMessage]:
    seniority = resolved.seniority.value if resolved.seniority else "any"
    return [
        SystemMessage(PLAN_SYSTEM),
        HumanMessage(
            f"Role: {resolved.role}\nSeniority requested: {seniority}\n"
            f"Location: {resolved.location_label}\n{broaden_note}".strip()
        ),
    ]


def fetch_messages(plan: SearchPlan, round_no: int, unique_so_far: int) -> list[BaseMessage]:
    variants = ", ".join(f'"{v}"' for v in plan.title_variants)
    return [
        SystemMessage(FETCH_SYSTEM),
        HumanMessage(
            f"Fetch round {round_no}. Title variants in priority order: {variants}.\n"
            f"Target: {plan.target_postings} unique postings. Already collected: {unique_so_far}.\n"
            f"Location: {plan.where or 'whole country'} ({plan.country_code}), "
            f"last {plan.max_days_old} days."
        ),
    ]


def relevance_messages(role: str, seniority: str | None, titles: list[str]) -> list[BaseMessage]:
    numbered = "\n".join(f"{i}. {t}" for i, t in enumerate(titles))
    return [
        SystemMessage(RELEVANCE_SYSTEM),
        HumanMessage(
            f"Requested role: {role} (seniority: {seniority or 'any'})\nTitles:\n{numbered}"
        ),
    ]
