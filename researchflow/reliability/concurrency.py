"""One in-flight request, paced starts and a shared upstream cooldown."""

import asyncio
import math
from asyncio import sleep
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import monotonic


class RequestGate:
    """Coordinate callers sharing this gate in one event loop, not OS processes.

    The lock covers admission and response consumption. A single connection
    limit in HTTPX alone would not space request starts or share Retry-After.
    """

    def __init__(self, *, min_interval: float) -> None:
        if not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError("Request interval must be finite and non-negative")
        self._min_interval = min_interval
        self._lock = asyncio.Lock()
        self._next_start = 0.0
        self._cooldown_until = 0.0

    @property
    def min_interval(self) -> float:
        """Return the minimum gap between admitted HTTP request starts."""
        return self._min_interval

    def defer_for(self, seconds: float) -> None:
        """Extend shared cooldown; a later short hint never shortens it."""
        if math.isnan(seconds) or seconds < 0:
            raise ValueError("Cooldown must be non-negative")
        self._cooldown_until = max(self._cooldown_until, monotonic() + seconds)

    @asynccontextmanager
    async def slot(self, *, deadline: float, check_open: Callable[[], None]) -> AsyncIterator[None]:
        """Bound admission/HTTP by the caller's deadline; preserve cancellation."""
        check_open()
        async with asyncio.timeout(max(0.0, deadline - monotonic())):
            async with self._lock:
                while True:
                    check_open()
                    now = monotonic()
                    ready_at = max(self._next_start, self._cooldown_until)
                    if now >= deadline or ready_at >= deadline:
                        # Admission failure bypasses HTTP retry normalization.
                        raise TimeoutError("Request admission exceeded operation budget")
                    if ready_at <= now:
                        self._next_start = now + self._min_interval
                        break
                    await sleep(ready_at - now)
                yield

    @asynccontextmanager
    async def drain(self) -> AsyncIterator[None]:
        """Wait for the current slot, without pacing a client close as HTTP."""
        async with self._lock:
            yield
