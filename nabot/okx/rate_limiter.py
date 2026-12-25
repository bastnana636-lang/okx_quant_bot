"""Lightweight async sliding-window rate limiter per OKX endpoint bucket."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from typing import Dict, Tuple


class AsyncRateLimiter:
    """Enforces max N requests per window_s seconds per bucket key."""

    def __init__(self, limits: Dict[str, Tuple[int, float]] | None = None, default_limit: Tuple[int, float] = (18, 2.0)):
        self._limits = dict(limits or {})
        self._default_limit = default_limit
        self._windows: Dict[str, deque[float]] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    async def acquire(self, bucket: str) -> None:
        max_calls, period = self._limits.get(bucket, self._default_limit)
        lock = self._locks.setdefault(bucket, asyncio.Lock())
        window = self._windows.setdefault(bucket, deque())

        async with lock:
            while True:
                now = time.monotonic()
                while window and now - window[0] >= period:
                    window.popleft()
                if len(window) < max_calls:
                    window.append(now)
                    return
                wait_s = max(0.01, period - (now - window[0]) + 0.005)
                await asyncio.sleep(wait_s)
