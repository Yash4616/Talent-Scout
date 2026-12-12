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
