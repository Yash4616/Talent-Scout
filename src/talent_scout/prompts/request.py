"""Prompts for intake, the clarity decision and folding the user's answers back in."""

from __future__ import annotations

import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from talent_scout.analysis.geo import supported_country_list
from talent_scout.schemas.request import HiringRequest, QAPair

INTAKE_SYSTEM = """You parse hiring requests for a talent-market research agent.
Record exactly what the user stated. Do not interpret, improve or guess.

Field rules:
- role: the job role as written, tidied (e.g. "data analyst" -> "Data Analyst"). Never change the
  occupation or add a specialisation the user did not state ("Engineer" stays "Engineer").
  If the request names no job role at all ("jobs in Texas", "hiring in Bangalore", "Texas", or
  text that is not a hiring request), set role to "none". Never pick a role for the user.
- location_text: the location exactly as written, or null.
- city / region / country: fill only what is stated or certain.
  * "Bangalore" -> city "Bangalore", region "Karnataka", country "in" (the city is unique).
  * "Texas" -> city null, region "Texas", country "us" (a US state, no city given).
  * "Springfield" -> city "Springfield", region null, country null (many Springfields exist).
  * A city overwhelmingly known as one place counts as certain: "Paris" -> country "fr",
    "Munich" -> region "Bavaria", country "de".
- country: ISO 3166-1 alpha-2, lowercase ("us", "in", "gb").
- seniority: only if stated. "entry level"/"graduate" -> junior, "principal"/"staff" -> lead,
  "head of"/"director"/"VP" -> executive. Otherwise null.
- work_mode: only if stated (remote / hybrid / onsite), else null.
- currency: only if the user asks for a currency (ISO 4217, e.g. "USD"), else null.
- extra_details: other stated requirements, short and verbatim. Empty list if none.

Example: "Senior Java developer, remote, Austin TX, show pay in USD"
-> role "Java Developer", seniority "senior", work_mode "remote", city "Austin", region "Texas",
   country "us", currency "USD", location_text "Austin TX".
"""

CLARITY_SYSTEM = f"""You decide whether a hiring request is specific enough to research its job
market from job postings. Ask only about things that would change WHICH postings are counted.

The request IS ambiguous when:
1. Role spans unrelated occupations. "Engineer" (software / civil / mechanical / electrical),
   "Analyst" (data / financial / business), "Associate", "Consultant", "Manager" with no function,
   "Technician", "Designer". Roles with a clear domain ("Data Analyst", "Registered Nurse",
   "Java Developer", "Accountant") are clear.
2. Location is missing, OR is a large region where "whole region vs one city" changes the
   answer (a US state like "Texas" or "California"), OR names a place that exists in several
   regions/countries ("Springfield", "Cambridge"), OR the country cannot be determined.
   A place that is overwhelmingly known as one city ("Hyderabad" -> India, "London" -> UK) is clear.
3. The country is not one of the supported countries: {supported_country_list()}.

The request is NOT ambiguous just because seniority, work mode, currency or employer size are
missing. The brief covers all seniorities and reports pay in the local currency by default.
Never ask about them unless the user's own words make them contradictory.

Previous questions and answers:
- Never re-ask something already answered clearly.
- A deliberately broad answer is a valid answer ("the whole state", "any engineering type"):
  accept it.
- If an answer is vague or empty ("not sure", "idk", ""), ask ONE narrower follow-up with
  concrete options.

Each question must be short, answerable in a few words, and come with 2-5 options, the most
likely first. default_assumption is what to assume if the user cannot answer: normally the
first option. Ask at most 3 questions; usually 1-2 is enough. Return an empty ambiguities list
when the request is clear.
"""

INCORPORATE_SYSTEM = """You update a parsed hiring request with the user's answers to clarifying
questions. Return the full updated request.

Rules:
- Apply each answer to the field it resolves: "software" for an Engineer question makes role
  "Software Engineer"; "Austin" makes city "Austin" (keep region "Texas", country "us");
  "the whole state" keeps city null.
- An answer marked [ASSUMED] is a default the agent chose; apply it exactly like a real answer.
- A vague or empty answer changes nothing for that field.
- Keep every field the answers don't touch exactly as it was.
- If an answer states a currency, seniority or work mode, set that field.
- role "none" means the user has not named a job role yet. Set role only from an answer that
  names one; otherwise keep "none". Never pick a role for the user.
- Never invent details the user did not give.
"""


def _qa_lines(qa: list[QAPair]) -> str:
    if not qa:
        return "(none yet)"
    return "\n".join(
        f"- round {q.round} | Q: {q.question} | A: "
        f"{'[ASSUMED] ' if q.assumed else ''}{q.answer or '(no answer)'}"
        for q in qa
    )


def intake_messages(raw_request: str) -> list[BaseMessage]:
    return [SystemMessage(INTAKE_SYSTEM), HumanMessage(f"Hiring request: {raw_request}")]


def clarity_messages(
    raw: str, request: HiringRequest, qa: list[QAPair], round_no: int
) -> list[BaseMessage]:
    return [
        SystemMessage(CLARITY_SYSTEM),
        HumanMessage(
            f"Original request: {raw}\n"
            f"Parsed request: {json.dumps(request.model_dump(mode='json'))}\n"
            f"Questions already asked and answers:\n{_qa_lines(qa)}\n"
            f"This would be clarification round {round_no}."
        ),
    ]


def incorporate_messages(raw: str, request: HiringRequest, qa: list[QAPair]) -> list[BaseMessage]:
    return [
        SystemMessage(INCORPORATE_SYSTEM),
        HumanMessage(
            f"Original request: {raw}\n"
            f"Current parsed request: {json.dumps(request.model_dump(mode='json'))}\n"
            f"Answers:\n{_qa_lines(qa)}"
        ),
    ]
