"""Where a run's time goes, measured from LangGraph's task events (start and finish of each node).

Parallel workers overlap, so a stage's time is the length of the union of its tasks' intervals
(wall-clock), not the sum. Time spent waiting for a human at a pause is not counted: no task is
running then.

A run that pauses for a human is driven in several segments, often by different processes (each
Streamlit rerun builds a new session). The session saves `snapshot()` after every segment and
`restore()`s it when a session for the same thread is built, so the figures cover the whole run.

`active()` is the run's working time: the seconds spent inside the session's drives (between
`begin()` and `end()`), plus what earlier segments carried over. The run-level time limit is
measured on it, so a human pause never counts against the limit.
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


def _seconds(value: object) -> float:
    return float(value) if isinstance(value, int | float) and value > 0 else 0.0


class RunTimer:
    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._open: dict[str, tuple[str, float]] = {}
        self.intervals: list[tuple[str, float, float]] = []  # (node, start, end)
        self._lock = threading.Lock()
        # carried over from earlier segments of the same run (see restore)
        self._carried_stages: dict[str, float] = {}
        self._carried_total = 0.0
        self._carried_active = 0.0
        # this timer's own drives
        self._active_done = 0.0
        self._segment_start: float | None = None

    # ---- run segments (active time) -------------------------------------------------------------
    def begin(self) -> None:
        """A drive of the graph starts: active time runs from now."""
        with self._lock:
            if self._segment_start is None:
                self._segment_start = self._clock()

    def end(self) -> None:
        """The drive ended (finished, paused for a human, or was cut off)."""
        with self._lock:
            if self._segment_start is not None:
                self._active_done += self._clock() - self._segment_start
                self._segment_start = None

    def active(self) -> float:
        """Seconds of working time in this run so far, pauses excluded (not rounded)."""
        with self._lock:
            running = self._clock() - self._segment_start if self._segment_start is not None else 0
            return self._carried_active + self._active_done + running

    # ---- carrying totals across segments -------------------------------------------------------
    def restore(self, saved: dict | None) -> None:
        """Start from the totals an earlier segment saved (None: a new run).

        Everything this timer recorded itself is dropped: the saved totals already include it
        whenever it was recorded for the same run, so keeping it would count it twice.
        """
        saved = saved if isinstance(saved, dict) else {}
        stages = saved.get("stages")
        with self._lock:
            self._open.clear()
            self.intervals = []
            self._active_done = 0.0
            self._segment_start = None
            self._carried_stages = (
                {str(k): _seconds(v) for k, v in stages.items() if _seconds(v)}
                if isinstance(stages, dict)
                else {}
            )
            self._carried_total = _seconds(saved.get("total"))
            self._carried_active = _seconds(saved.get("active"))

    def snapshot(self) -> dict:
        """Totals so far (carried plus this timer's own), unrounded, to save after a drive."""
        stages = self._stage_seconds()
        return {"stages": stages, "total": self._total_seconds(), "active": self.active()}

    def _total_seconds(self) -> float:
        with self._lock:
            return self._carried_total + _union_length([(a, b) for _, a, b in self.intervals])

    def _stage_seconds(self) -> dict[str, float]:
        with self._lock:
            grouped: dict[str, list[tuple[float, float]]] = {}
            for node, a, b in self.intervals:
                grouped.setdefault(STAGES.get(node, node), []).append((a, b))
            seconds = dict(self._carried_stages)
        for stage, spans in grouped.items():
            seconds[stage] = seconds.get(stage, 0.0) + _union_length(spans)
        return seconds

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
        """Seconds per stage over the whole run, earlier segments included."""
        seconds = self._stage_seconds()
        order = list(dict.fromkeys(STAGES.values()))
        return {
            stage: round(seconds[stage], 1)
            for stage in sorted(seconds, key=lambda s: order.index(s) if s in order else 99)
        }

    def total(self) -> float:
        return round(self._total_seconds(), 1)
