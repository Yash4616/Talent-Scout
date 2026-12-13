"""Where a run's time goes, measured from LangGraph's task events (start and finish of each node).

Parallel workers overlap, so a stage's time is the length of the union of its tasks' intervals
(wall-clock), not the sum. Time spent waiting for a human at a pause is not counted: no task is
running then.
"""

from __future__ import annotations

import threading
import time

STAGES: dict[str, str] = {
    "load_prefs": "understand request",
    "intake": "understand request",
    "assess_clarity": "understand request",
    "clarify": "understand request",
    "incorporate_answers": "understand request",
    "assume_defaults": "understand request",
    "resolve_request": "understand request",
    "plan_search": "plan search",
    "review_plan": "plan search",
    "broaden_search": "plan search",
    "fetch_agent": "fetch postings",
    "run_tools": "fetch postings",
    "fetch_direct": "fetch postings",
    "process_postings": "relevance check",
    "prepare_analysis": "analyse postings",
    "analyse_batch": "analyse postings",
    "canonicalize_skills": "analyse postings",
    "compute_stats": "statistics",
    "build_insights": "statistics",
    "write_brief": "write brief",
    "validate_brief": "write brief",
    "template_brief": "write brief",
    "finalize": "write brief",
    "save_prefs": "write brief",
}


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for a, b in sorted(intervals):
        if b <= end:
            continue
        total += b - max(a, end)
        end = b
    return total


class RunTimer:
    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._open: dict[str, tuple[str, float]] = {}
        self.intervals: list[tuple[str, float, float]] = []  # (node, start, end)
        self._lock = threading.Lock()

    def task_started(self, task_id: str, node: str) -> None:
        with self._lock:
            self._open[task_id] = (node, self._clock())

    def task_finished(self, task_id: str) -> None:
        with self._lock:
            opened = self._open.pop(task_id, None)
            if opened:
                self.intervals.append((opened[0], opened[1], self._clock()))

    def on_task_event(self, event: dict) -> None:
        """Feed one `stream_mode="tasks"` event."""
        task_id, node = event.get("id"), event.get("name")
        if not task_id or not node:
            return
        if "result" in event or "error" in event:
            self.task_finished(task_id)
        else:
            self.task_started(task_id, node)

    def by_stage(self) -> dict[str, float]:
        with self._lock:
            grouped: dict[str, list[tuple[float, float]]] = {}
            for node, a, b in self.intervals:
                grouped.setdefault(STAGES.get(node, node), []).append((a, b))
        order = list(dict.fromkeys(STAGES.values()))
        return {
            stage: round(_union_length(grouped[stage]), 1)
            for stage in sorted(grouped, key=lambda s: order.index(s) if s in order else 99)
        }

    def total(self) -> float:
        with self._lock:
            return round(_union_length([(a, b) for _, a, b in self.intervals]), 1)
