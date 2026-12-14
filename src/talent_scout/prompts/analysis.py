"""Prompts for per-posting extraction, skill canonicalisation and the brief narrative."""

from __future__ import annotations

import json

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from talent_scout.schemas.posting import Posting

EXTRACT_SYSTEM = """You extract facts from job postings for market analysis. Each posting text
may be a truncated snippet. Extract only what the text says; never infer from the title alone.

For each posting return one item with the posting's id copied exactly:
- skills: what a candidate must KNOW, USE or DO, required or preferred: tools, software,
  libraries, technologies, programming languages, named methods and practices (acronyms too),
  named procedures of the trade, certifications, named regulations or standards ("SQL",
  "Power BI", "A/B testing", "financial modelling", "CPA", "IFRS", "HACCP", "BIM",
  "payroll processing", "conveyancing").
  Each named item counts on its own, including every item in brackets, slashes, lists and
  "and"/"or" phrases, and the term before a bracket: "Revit (Dynamo, Navisworks)" gives Revit,
  Dynamo and Navisworks; "AutoCAD/Revit" and "React or Angular" give both. One quote may back
  several skills.
  A named procedure the candidate performs is a skill; a generic duty is not.
  Exclude: generic traits ("communication", "team player", "attention to detail"); department
  or team names ("Sales", "Engineering", "Customer Success"); the company's products, markets
  or business metrics ("OEM", "deposits", "lead conversion"); the employer's own credentials,
  awards, ratings or designations ("Great Place to Work", "Fortune 500", "Magnet status") and
  its own programmes, frameworks, benefits or culture ("our clinical ladder based on Benner's
  model", "shared governance", "mentoring programme"): they describe the employer, not what a
  candidate must know; generic duties that restate the job ("reporting", "data analysis" for an
  analyst); degrees and years of experience. A named method or framework is a skill only when
  the candidate is asked to know or use it, not when the employer says it works that way.
  Use the common short name. Each skill needs `evidence`: the exact words
  from the posting (a verbatim copy, at most 8 words). If you cannot quote it, leave it out.
  Give the bare skill name without words like "skills", "experience", "knowledge" or
  "pipelines": "strong Excel skills" -> "Excel".
- work_mode: "remote", "hybrid" or "onsite" only if the text says so explicitly, with the exact
  words as work_mode_evidence; otherwise "unknown" and null.
- seniority: only if the text states the level explicitly; otherwise null.
- salary_text: a pay amount copied exactly from the text (e.g. "₹8-12 LPA", "$45/hour"), or null.
  Never compute or convert pay. salary_period: the period stated with it, else "unknown".
Return an item for every posting, even if it has nothing to extract.
"""

SKILL_CANON_SYSTEM = """You normalise skill names so the same skill is counted once.
For every raw string return a mapping with `raw` copied exactly and a `canonical` name:
- Merge spelling variants, abbreviations, casing, spacing and version numbers into the standard
  name (a product written as two words is still one product: "Pager Duty" -> "PagerDuty"):
  "Postgres" -> "PostgreSQL", "MS Excel" -> "Excel", "Python 3" -> "Python",
  "powerbi" -> "Power BI", "ML" -> "Machine Learning".
- Do NOT merge different skills: "Tableau" stays separate from "Power BI", "SQL" stays separate
  from "PostgreSQL", "Python" stays separate from "pandas".
- If a raw string is already canonical, return it unchanged.
"""

BRIEF_SYSTEM = """You write the narrative of a talent-market brief that a customer success
manager will hand to a hiring client. All analysis is already done: you receive computed
insights, each with an id, a confidence tag and display-ready facts.

Hard rules (a validator checks them and rejects the draft otherwise):
1. Use ONLY numbers that appear in the facts or signals given, copied exactly as written
   (same rounding, same currency format). Never compute, total, average or estimate anything.
2. insights: exactly one entry per given insight, same insight_id, one sentence each.
   Keep each insight's qualifiers: an estimate stays called an estimate, a figure from the
   analysed sample is never presented as the whole market, and a stated basis ("of the
   postings from the last 30 days") is kept. Do not drop a figure the insight states.
   A count of relevant postings is how many were found; never describe it as "analysed" or
   "read". How many postings were read in depth is a different number.
3. Each insight's confidence is printed beside it, so High and Medium findings are stated
   plainly, with no hedge words. Low findings end with a short clause saying they rest on few
   postings (e.g. ", based on few postings"). Never start a sentence with a hedge word or
   with the confidence label itself ("High:", "Low:").
4. summary: 2-3 sentences covering demand, pay (or the lack of disclosed pay) and the skills to
   lead with. No bullet points.
5. outlook_reason: one line that explains the GIVEN outlook label using the given signals.
   The label is from the HIRING CLIENT's side: Favourable = little employer competition, so
   easier to hire; Competitive = many employers hiring the same people; Hard to fill = heavy,
   broad demand. Low posting volume therefore SUPPORTS Favourable; never write "despite".
   If enough_data is false, say plainly that too few postings were found to judge, and that
   the label is indicative only. Do not argue for a different label.
6. suggested_title: exactly one of title_candidates, character for character.
7. lead_skills: 3-6 names from skill_candidates, character for character, most requested first.
Write in plain, specific business English. No hype, no filler.
"""


def extract_messages(postings: list[Posting], char_limit: int) -> list[BaseMessage]:
    blocks = []
    for p in postings:
        text = p.description[:char_limit]
        blocks.append(f'<posting id="{p.id}">\nTitle: {p.title}\n{text}\n</posting>')
    return [SystemMessage(EXTRACT_SYSTEM), HumanMessage("\n\n".join(blocks))]


def skill_canon_messages(raw_skills: list[str]) -> list[BaseMessage]:
    return [SystemMessage(SKILL_CANON_SYSTEM), HumanMessage(json.dumps(raw_skills))]


def brief_messages(payload: dict, feedback: list[str] | None = None) -> list[BaseMessage]:
    msgs: list[BaseMessage] = [
        SystemMessage(BRIEF_SYSTEM),
        HumanMessage(json.dumps(payload, indent=1, default=str)),
    ]
    if feedback:
        msgs.append(
            HumanMessage(
                "Your previous draft failed validation. Fix exactly these problems and keep "
                "everything else:\n- " + "\n- ".join(feedback)
            )
        )
    return msgs
