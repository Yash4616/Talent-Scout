"""Drive the graph for one request: start, stream progress, pause on interrupts, resume.

The CLI and the Streamlit UI both use this, so pause and resume behave identically in each.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from langgraph.types import Command

from talent_scout.config import Settings, get_settings
from talent_scout.graph.builder import build_graph, sqlite_persistence
from talent_scout.graph.context import ScoutContext
from talent_scout.infra.cache import SqliteKV
from talent_scout.llm.router import LLMRouter, run_time_budget
from talent_scout.tools.adzuna import AdzunaClient

log = logging.getLogger(__name__)

NODE_LABELS = {
    "load_prefs": "Loading saved preferences",
    "intake": "Reading the hiring request",
    "assess_clarity": "Checking whether the request is clear",
    "clarify": "Reading your answers",
    "incorporate_answers": "Applying your answers",
    "assume_defaults": "Proceeding on stated assumptions",
    "resolve_request": "Resolving location and currency",
    "plan_search": "Drafting the search plan",
    "review_plan": "Reading your plan decision",
    "fetch_agent": "Agent choosing searches",
    "run_tools": "Fetching job postings",
    "fetch_direct": "Fetching job postings (direct)",
    "process_postings": "Removing duplicates and irrelevant postings",
    "broaden_search": "Too few postings: broadening the search",
    "prepare_analysis": "Preparing analysis batches",
    "analyse_batch": "Analysing a batch of postings",
    "canonicalize_skills": "Merging skill-name variants",
    "compute_stats": "Computing pay, demand and skill statistics",
    "build_insights": "Scoring insights and outlook",
    "write_brief": "Writing the brief",
    "validate_brief": "Checking every number in the brief",
    "template_brief": "Using the verified template wording",
    "finalize": "Assembling the brief",
    "save_prefs": "Saving preferences",
}

# incomplete: the run stopped between steps (process killed, page refreshed while working); it can
# be continued from its last checkpoint with ScoutSession.continue_run().
Status = Literal["needs_input", "done", "aborted", "cancelled", "incomplete"]


@dataclass
class RunResult:
    status: Status
    interrupt: dict | None
    values: dict[str, Any]


def missing_keys(settings: Settings | None = None) -> list[str]:
    """Keys without which a run can't produce a real brief."""
    s = settings or get_settings()
    required = (
        ("ADZUNA_APP_ID", s.adzuna_app_id),
        ("ADZUNA_APP_KEY", s.adzuna_app_key),
        ("GROQ_API_KEY", s.groq_api_key),
    )
    return [name for name, value in required if not value]


def build_app(settings: Settings | None = None):
    """Wire real dependencies: durable SQLite persistence, Adzuna, the LLM router, caches."""
    s = settings or get_settings()
    saver, store = sqlite_persistence(s.checkpoint_db, s.store_db)
    cache = SqliteKV(Path(s.cache_dir) / "cache.sqlite")
    graph = build_graph(saver, store)
    # One router and one jobs client for the whole process, so the per-minute token and call
    # budgets, the circuit breakers and the caches are shared by every run (and every Streamlit
    # user), which is what the providers' limits actually apply to.
    llm = LLMRouter.from_settings(s, cache=cache)
    jobs = AdzunaClient.from_settings(s, cache=cache)

    def context(review_plan: bool | None = None) -> ScoutContext:
        return ScoutContext(
            llm=llm,
            jobs=jobs,
            cache=cache,
            review_plan=review_plan,
            run_time_limit_s=s.run_time_limit_s,
            analysis_sample_size=s.analysis_sample_size,
        )

    return graph, context


# Cache namespace for each thread's time totals so far, keyed by thread id: a run paused for a
# human is resumed by a new session (each Streamlit rerun, or a CLI --thread in a new process).
TIMING_NS = "run-timing"


class ScoutSession:
    def __init__(self, graph, context: ScoutContext, thread_id: str | None = None):
        self.graph = graph
        self.context = context
        self.thread_id = thread_id or str(uuid.uuid4())
        self.config = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 100}
        # Time by stage and the active time behind the run's time limit cover the whole run:
        # start from what earlier segments of this thread saved. Loaded once per session, and
        # this session's own drives add to it in memory, so nothing is counted twice.
        try:
            saved = self.context.cache.get(TIMING_NS, self.thread_id)
        except Exception as exc:  # an unreadable entry only loses earlier segments' figures
            log.warning("could not load run timing for thread %s: %s", self.thread_id, exc)
            saved = None
        self.context.timer.restore(saved)

    def start(
        self,
        raw_request: str,
        user_id: str = "anonymous",
        on_event: Callable[[str, dict], None] | None = None,
        on_start: Callable[[str], None] | None = None,
    ) -> RunResult:
        # One run per thread: list fields accumulate through reducers, so a second request on a
        # used thread would mix two runs' postings and notes. Resume it, or use a new thread.
        if self.graph.get_state(self.config).values:
            raise ValueError(
                f"thread {self.thread_id} already holds a run; resume it or start a new thread"
            )
        # A new run: totals saved under a reused thread id (e.g. after the checkpoint database
        # was deleted) belong to an older run, so start from zero and overwrite them.
        self.context.timer.restore(None)
        self._save_timing()
        return self._drive({"raw_request": raw_request, "user_id": user_id}, on_event, on_start)

    def resume(
        self,
        value: Any,
        on_event: Callable[[str, dict], None] | None = None,
        on_start: Callable[[str], None] | None = None,
    ) -> RunResult:
        return self._drive(Command(resume=value), on_event, on_start)

    def continue_run(
        self,
        on_event: Callable[[str, dict], None] | None = None,
        on_start: Callable[[str], None] | None = None,
    ) -> RunResult:
        """Carry on an incomplete run from its last checkpoint (no input needed)."""
        return self._drive(None, on_event, on_start)

    def current(self) -> RunResult:
        return self._result()

    def _drive(self, payload: Any, on_event, on_start=None) -> RunResult:
        """`on_event(node, update)` fires when a step finishes; `on_start(node)` when one
        begins, so a UI can name the step it is waiting on (a model call can take a minute)."""
        timer = self.context.timer
        timer.begin()  # active time runs only while the graph is driven, never during a pause
        try:
            # LLM calls in this drive never wait for token budget past the run's time limit
            with run_time_budget(self.context.time_left):
                for mode, chunk in self.graph.stream(
                    payload, self.config, context=self.context, stream_mode=["updates", "tasks"]
                ):
                    if mode == "tasks":
                        timer.on_task_event(chunk)
                        if on_start and "input" in chunk and chunk.get("name"):
                            on_start(chunk["name"])  # a start event; finish events carry "result"
                        continue
                    for node, update in chunk.items():
                        if node != "__interrupt__" and on_event:
                            on_event(node, update or {})
        finally:
            timer.end()
            self._save_timing()
        return self._result()

    def _save_timing(self) -> None:
        """Save the run's time totals so far (carried plus this session's), for the next
        session on this thread. Overwrites: the totals already include the earlier segments."""
        try:
            self.context.cache.set(TIMING_NS, self.thread_id, self.context.timer.snapshot())
        except Exception as exc:  # timing is a report, never a reason to fail a run
            log.warning("could not save run timing for thread %s: %s", self.thread_id, exc)

    def _result(self) -> RunResult:
        snap = self.graph.get_state(self.config)
        values = dict(snap.values)
        if snap.interrupts:
            return RunResult("needs_input", snap.interrupts[0].value, values)
        if values.get("brief"):
            return RunResult("done", None, values)
        if values.get("cancelled"):
            return RunResult("cancelled", None, values)
        if snap.next:  # steps still scheduled but nothing running: the run was cut off
            return RunResult("incomplete", None, values)
        return RunResult("aborted", None, values)


def write_run(values: dict[str, Any], out_dir: str | Path) -> Path:
    """Write brief.json, brief.md, questions.md and postings.jsonl (the evidence)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    brief = values["brief"]
    (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out / "brief.md").write_text(values["brief_markdown"], encoding="utf-8")

    qa = brief.run_notes.questions_asked
    lines = [f"# Questions asked for: {brief.run_notes.request_text}", ""]
    if not qa:
        lines.append("The request was clear; the agent asked no clarifying questions.")
    for q in qa:
        lines.append(f"- Round {q.round}: **{q.question}**")
        lines.append(
            f"  - Answer: {q.answer or '(no answer)'}"
            + (" *(assumed by the agent)*" if q.assumed else "")
        )
    lines += ["", f"Plan review: {brief.run_notes.plan_review}"]
    (out / "questions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats, extractions = values["stats"], values.get("extractions") or {}
    salaries = {o.posting_id: o for o in stats.salary.observations}
    postings = values.get("postings") or {}
    with (out / "postings.jsonl").open("w", encoding="utf-8") as fh:
        for pid in values.get("relevant_ids") or []:
            p, ex, sal = postings[pid], extractions.get(pid), salaries.get(pid)
            fh.write(
                json.dumps(
                    {
                        "id": p.id,
                        "title": p.title,
                        "company": p.company,
                        "location": p.location_display,
                        "created": p.created,
                        "url": p.url,
                        "salary_annual_midpoint": sal.midpoint if sal else None,
                        "salary_source": sal.source if sal else None,
                        "salary_is_predicted": p.salary_is_predicted,
                        "skills": [s.name for s in ex.skills] if ex else None,
                        "work_mode": ex.work_mode.value if ex else None,
                    },
                    default=str,
                )
                + "\n"
            )
    return out
