"""Bounded, process-local admission for synchronous chat requests."""

from __future__ import annotations

import threading
import time
import math
from contextlib import contextmanager
from typing import Iterator


class ChatAdmissionError(RuntimeError):
    def __init__(self, category: str):
        self.category = category
        super().__init__("Chat capacity is unavailable.")


class ChatAdmissionController:
    """Bound admitted requests and waiters within one application process."""

    def __init__(self, *, max_inflight: int, max_waiters: int, max_wait_seconds: float) -> None:
        if isinstance(max_inflight, bool) or not isinstance(max_inflight, int) or max_inflight < 1:
            raise ValueError("max_inflight must be a positive integer.")
        if isinstance(max_waiters, bool) or not isinstance(max_waiters, int) or max_waiters < 0:
            raise ValueError("max_waiters must be a non-negative integer.")
        if (
            isinstance(max_wait_seconds, bool)
            or not isinstance(max_wait_seconds, (int, float))
            or not math.isfinite(max_wait_seconds)
            or max_wait_seconds < 0
        ):
            raise ValueError("max_wait_seconds must be a non-negative number.")
        self.max_inflight = max_inflight
        self.max_waiters = max_waiters
        self.max_wait_seconds = float(max_wait_seconds)
        self._condition = threading.Condition()
        self._active = 0
        self._waiting = 0
        self._closing = False

    @contextmanager
    def admit(self) -> Iterator[None]:
        deadline = time.monotonic() + self.max_wait_seconds
        with self._condition:
            if self._closing:
                raise ChatAdmissionError("chat_shutting_down")
            if self._active >= self.max_inflight:
                if self.max_wait_seconds <= 0 or self._waiting >= self.max_waiters:
                    raise ChatAdmissionError("chat_capacity_exhausted")
                self._waiting += 1
                try:
                    while self._active >= self.max_inflight and not self._closing:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ChatAdmissionError("chat_admission_timeout")
                        self._condition.wait(remaining)
                    if self._closing:
                        raise ChatAdmissionError("chat_shutting_down")
                finally:
                    self._waiting -= 1
            self._active += 1

        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def close_and_drain(self, *, timeout: float) -> bool:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout < 0
        ):
            raise ValueError("timeout must be a non-negative number.")
        deadline = time.monotonic() + float(timeout)
        with self._condition:
            self._closing = True
            self._condition.notify_all()
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def snapshot(self) -> tuple[int, int, bool]:
        with self._condition:
            return self._active, self._waiting, self._closing
