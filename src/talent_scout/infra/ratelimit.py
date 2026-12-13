"""Client-side sliding-window rate limiter, so we throttle ourselves before the API throttles us."""

from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    def __init__(
        self, max_calls: int, window_s: float = 60.0, sleep=time.sleep, clock=time.monotonic
    ):
        self.max_calls = max_calls
        self.window_s = window_s
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()
        self._sleep = sleep
        self._clock = clock

    def acquire(self) -> float:
        """Block until a call is allowed. Returns seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self.window_s:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    return waited
                wait = self.window_s - (now - self._calls[0]) + 0.01
            self._sleep(wait)
            waited += wait


class TokenWindowLimiter:
    """Tokens-per-minute budget for one model (Groq's free tier limits tokens, not just calls).

    `acquire(estimate)` reserves tokens, waiting up to `max_wait` seconds for room; it returns
    a handle, or None if the budget stayed full (the caller then tries another provider instead
    of sending a request that would be rejected with 429). `settle(handle, actual)` replaces the
    estimate with the real usage reported by the API. A single request larger than the whole
    budget is let through once the window is empty, so it can never block forever.
    """

    def __init__(
        self, tokens_per_window: int, window_s: float = 60.0, sleep=time.sleep, clock=time.monotonic
    ):
        self.budget = tokens_per_window
        self.window_s = window_s
        self._used: deque[list[float]] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()
        self._sleep = sleep
        self._clock = clock

    def _in_window(self, now: float) -> float:
        while self._used and now - self._used[0][0] >= self.window_s:
            self._used.popleft()
        return sum(t for _, t in self._used)

    def acquire(self, tokens: int, max_wait: float = 60.0) -> list[float] | None:
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                used = self._in_window(now)
                if used + tokens <= self.budget or not self._used:
                    entry = [now, float(tokens)]
                    self._used.append(entry)
                    return entry
                wait = min(self.window_s - (now - self._used[0][0]) + 0.05, 5.0)
            if waited + wait > max_wait:
                return None
            self._sleep(wait)
            waited += wait

    def settle(self, handle: list[float] | None, actual_tokens: int | None) -> None:
        if handle is not None and actual_tokens:
            with self._lock:
                handle[1] = float(actual_tokens)
