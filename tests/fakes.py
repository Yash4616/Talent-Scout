"""Deterministic stand-ins for the LLM and the jobs API, so graph tests run offline."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from talent_scout.llm.router import LLMUnavailableError, Structured, StructuredOutputError
from talent_scout.schemas.analysis import (
    BatchExtraction,
    PostingExtraction,
    SkillCanonicalMap,
    SkillMention,
    TitleRelevanceBatch,
)
from talent_scout.schemas.brief import BriefNarrative, InsightText
from talent_scout.schemas.common import WorkMode
from talent_scout.schemas.plan import SearchPlanDraft
from talent_scout.schemas.posting import Posting
from talent_scout.schemas.request import ClarityAssessment, HiringRequest
from talent_scout.tools.adzuna import SearchResult

NOW = datetime(2026, 12, 12, 12, tzinfo=UTC)
SKILLS = ["SQL", "Python", "Excel", "Power BI", "Tableau"]


def make_postings(
    n: int,
    prefix: str = "p",
    title: str = "Data Analyst",
    area: tuple[str, ...] = ("India", "Karnataka", "Bangalore"),
    salary: bool = True,
) -> list[Posting]:
    out = []
    for i in range(n):
        skills = [s for j, s in enumerate(SKILLS) if (i + j) % 2 == 0]
        out.append(
            Posting(
                id=f"{prefix}{i}",
                title=title if i % 3 else f"Senior {title}",
                company=f"Company {i % 12}",
                location_display=area[-1],
                location_area=list(area),
                description=f"We need {', '.join(skills)}. Hybrid role. Job ref {prefix}{i}.",
                created=NOW - timedelta(days=i % 25),
                salary_min=600_000 + 10_000 * (i % 20) if salary and i % 2 == 0 else None,
                salary_max=900_000 + 10_000 * (i % 20) if salary and i % 2 == 0 else None,
                salary_is_predicted=False,
            )
        )
    return out


class FakeJobs:
    """Serves a fixed pool of postings per search phrase; can fail on demand."""

    def __init__(self, pool: dict[str, list[Posting]] | Callable[[str, dict], list[Posting]]):
        self.pool = pool
        self.calls: list[dict] = []

    def search(
        self, *, country, what, where, max_days_old, distance_km, max_results, title_only=False
    ):
        args = dict(
            country=country,
            what=what,
            where=where,
            max_days_old=max_days_old,
            distance_km=distance_km,
            max_results=max_results,
            title_only=title_only,
        )
        self.calls.append(args)
        found = self.pool(what, args) if callable(self.pool) else self.pool.get(what.lower(), [])
        return SearchResult(
            what=what, postings=found[:max_results], total_available=len(found), pages_fetched=1
        )


def _human_text(messages: list[BaseMessage]) -> str:
    return "\n".join(m.content for m in messages if isinstance(m, HumanMessage))


def default_handlers(
    request: HiringRequest,
    clarity: list[ClarityAssessment] | None = None,
    after_answers: HiringRequest | None = None,
    variants: list[str] | None = None,
) -> dict[type, Callable]:
    clarity_queue = list(clarity or [])

    def clarity_handler(_):
        return clarity_queue.pop(0) if clarity_queue else ClarityAssessment(reasoning="clear")

    def plan_handler(_):
        return SearchPlanDraft(
            title_variants=variants or [request.role.lower()], rationale="test", target_postings=100
        )

    def extract_handler(messages):
        text = _human_text(messages)
        items = []
        for pid, body in re.findall(r'<posting id="(.*?)">(.*?)</posting>', text, re.S):
            skills = [SkillMention(name=s, evidence=s) for s in SKILLS if s in body]
            items.append(
                PostingExtraction(
                    posting_id=pid,
                    skills=skills,
                    work_mode=WorkMode.HYBRID if "Hybrid" in body else WorkMode.UNKNOWN,
                    work_mode_evidence="Hybrid role" if "Hybrid" in body else None,
                )
            )
        return BatchExtraction(items=items)

    def relevance_handler(messages):
        lines = re.findall(r"^(\d+)\. (.*)$", _human_text(messages), re.M)
        return TitleRelevanceBatch(
            judgements=[
                {
                    "index": int(i),
                    "relevant": "analyst" in t.lower() or "engineer" in t.lower(),
                    "reason": "test",
                }
                for i, t in lines
            ]
        )

    def brief_handler(messages):
        payload = json.loads(next(m.content for m in messages if isinstance(m, HumanMessage)))
        ins = payload["insights"]
        return BriefNarrative(
            summary=" ".join(i["reference_wording"] for i in ins[:2]),
            insights=[InsightText(insight_id=i["id"], text=i["reference_wording"]) for i in ins],
            outlook_reason=f"{payload['outlook']['label']} given the demand signals.",
            suggested_title=payload["title_candidates"][0],
            lead_skills=payload["skill_candidates"][:3] or ["x"],
        )

    return {
        HiringRequest: (
            lambda m: after_answers if after_answers and "Answers:" in _human_text(m) else request
        ),
        ClarityAssessment: clarity_handler,
        SearchPlanDraft: plan_handler,
        BatchExtraction: extract_handler,
        TitleRelevanceBatch: relevance_handler,
        SkillCanonicalMap: lambda m: SkillCanonicalMap(mappings=[]),
        BriefNarrative: brief_handler,
    }


def search_then_stop(messages: list[BaseMessage]) -> AIMessage:
    """Tool-calling script, as the fetch prompt asks: every unsearched variant in one turn
    (run in parallel), then stop."""
    text = _human_text(messages)
    variants = re.findall(r'"([^"]+)"', text.split("Target:")[0])
    done = {
        m.content.split("'")[1]
        for m in messages
        if isinstance(m, ToolMessage) and m.content.startswith("search '")
    }
    todo = [v for v in variants if v not in done]
    if not todo:
        return AIMessage(content="Finished searching.")
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "id": f"call_{len(done)}_{i}",
                "args": {"what": v, "max_results": 200},
            }
            for i, v in enumerate(todo)
        ],
    )


class ScriptedLLM:
    def __init__(
        self,
        handlers: dict[type, Callable[[list[BaseMessage]], Any]],
        tool_script: Callable[[list[BaseMessage]], AIMessage] | None = search_then_stop,
        fail_schemas: set[type] | None = None,
    ):
        self.handlers = handlers
        self.tool_script = tool_script
        self.fail_schemas = fail_schemas or set()
        self.calls: list[str] = []

    def structured(self, schema, messages, role="reasoning"):
        self.calls.append(schema.__name__)
        handler = self.handlers.get(schema)
        if handler is None or schema in self.fail_schemas:
            raise StructuredOutputError(f"fake: no handler for {schema.__name__}")
        value = handler(messages)
        if isinstance(value, Exception):
            raise value
        return Structured(value, "fake/model", 1)

    def with_tools(self, messages, tools, role="reasoning"):
        self.calls.append("with_tools")
        if self.tool_script is None:
            raise LLMUnavailableError("fake: tools unavailable")
        return self.tool_script(messages), "fake/model"
