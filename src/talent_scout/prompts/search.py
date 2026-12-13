"""Prompts for planning the search, the tool-calling fetch agent and title relevance."""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from talent_scout.schemas.plan import SearchPlan
from talent_scout.schemas.request import ResolvedRequest

PLAN_SYSTEM = """You plan a job-postings search for a talent-market brief.

title_variants (1-5): search phrases employers actually put in job titles for THIS role.
- First: the requested role itself, in plain form (e.g. "data analyst").
- Then common synonyms that are the SAME job, e.g. "data analyst" -> "business intelligence
  analyst", "reporting analyst"; "software engineer" -> "software developer".
- Never adjacent but different roles: for "data analyst" NOT "data scientist", "data engineer",
  "data entry". The brief must describe one role, not a family.
- If a seniority was requested, put it in the first variant ("senior data analyst").
- No locations, no employer names, no boolean operators.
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

How to work:
1. Search the first title variant with max_results 100-200 (more for common roles).
2. If the unique-postings total is still below the target, search the next variant.
3. Stop calling tools when the target is reached, the variants are used up, or searches stop
   adding new postings. Never repeat a search you already made.
4. If a search returns an ERROR, you may retry it once; otherwise move on.
When finished, reply with one short sentence summarising what you searched. Do not call tools.
"""

RELEVANCE_SYSTEM = """You check whether job titles are the requested role.
Relevant: the same occupation at any seniority or level ("Senior Data Analyst", "Data Analyst II",
"Lead Data Analyst"), or with a domain/team qualifier ("Data Analyst - Marketing",
"Healthcare Data Analyst").
Not relevant: a different occupation that shares words ("Data Entry Operator", "Data Engineer",
"Data Scientist" for Data Analyst; "Civil Engineer" for Software Engineer); managers of the
function unless the role itself is a manager role; internships unless the requested seniority is
intern; titles too vague to tell (e.g. "Associate").
Seniority: if a specific seniority was requested, a title that explicitly states a clearly
different level ("Junior ..." when senior was requested) is not relevant. A title with no level
stated is relevant.
Judge every numbered title. Copy the index exactly. Keep reasons to a few words.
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
