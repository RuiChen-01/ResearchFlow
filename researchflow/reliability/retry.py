"""Bounded retries for idempotent reads; never retry whole Agent operations."""

import logging
import re
from asyncio import sleep
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from random import uniform
from time import monotonic

from researchflow.reliability.errors import AcademicError, ErrorCode

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3  # Includes the initial request.
BASE_BACKOFF = 3.0
MAX_BACKOFF = 8.0
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Convert seconds/HTTP-date to a delay; retain no raw header text."""
    if value is None:
        return None
    value = value.strip(" \t")
    if re.fullmatch(r"[0-9]+", value):
        # Very large values become infinity: the budget rejects, never truncates.
        return float(value)
    try:
        target = parsedate_to_datetime(value)
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        return max(0.0, (target - (now if now is not None else datetime.now(UTC))).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def _retryable(error: AcademicError) -> bool:
    """An explicit status allowlist takes precedence over broad categories."""
    if error.http_status is not None:
        return error.http_status in RETRYABLE_STATUSES
    return error.code in {ErrorCode.TIMEOUT, ErrorCode.NETWORK_ERROR}


async def retry_read[T](operation: Callable[[], Awaitable[T]], *, deadline: float, source: str) -> T:
    """Retry a failed read within the caller's shared monotonic time budget."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if monotonic() >= deadline:
            raise AcademicError(ErrorCode.TIMEOUT, source=source)
        try:
            return await operation()
        except AcademicError as error:
            if attempt == MAX_ATTEMPTS or not _retryable(error):
                raise
            backoff = min(MAX_BACKOFF, BASE_BACKOFF * 2 ** (attempt - 1))
            # Jitter above the 3-second floor survives the provider's pacing.
            jitter = uniform(0.0, min(1.0, MAX_BACKOFF - backoff))
            delay = max(backoff, error.retry_after_seconds or 0.0) + jitter
            if delay >= deadline - monotonic():
                # Honor a long Retry-After by stopping, never by retrying early.
                raise
            logger.warning("Academic read retry code=%s next_attempt=%d delay_seconds=%.3f", error.code.value, attempt + 1, delay)
            await sleep(delay)
    raise AssertionError("Retry attempt limit must be positive")
