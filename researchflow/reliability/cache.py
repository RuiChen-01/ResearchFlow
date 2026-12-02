"""Async byte-cache contract and bounded, process-local TTL/LRU storage."""

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

MAX_CACHE_VALUE_BYTES = 256 * 1024


class ResultCache(Protocol):
    """A caller-owned backend; keys contain digests and values contain JSON."""

    async def get(self, key: str) -> bytes | None: ...

    async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None: ...

    async def delete(self, key: str) -> None: ...


def make_cache_key(*, namespace: str, source: str, operation: str, parameters: dict[str, object]) -> str:
    """Canonicalize the validated parameter mapping, preserving query semantics."""
    payload = {"version": 1, "namespace": namespace, "source": source, "operation": operation, "parameters": parameters}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return "researchflow:paper:v1:" + hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class _Entry:
    value: bytes
    expires_at: float


class MemoryTTLCache:
    """Bound payload bytes and entry count; use only within one event loop.

    Methods do no I/O and contain no suspension points, so operations are
    atomic with respect to tasks in that loop. This is not a thread-safe store.
    Expiry is lazy; no cleanup task, disk persistence or network is created.
    """

    def __init__(self, *, max_entries: int = 128, max_bytes: int = 4 * 1024 * 1024, max_value_bytes: int = MAX_CACHE_VALUE_BYTES, clock: Callable[[], float] = monotonic) -> None:
        if any(type(limit) is not int or limit <= 0 for limit in (max_entries, max_bytes, max_value_bytes)):
            raise ValueError("Cache capacity limits must be positive integers")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._max_value_bytes = max_value_bytes
        self._clock = clock
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._bytes = 0

    def _remove(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._bytes -= len(entry.value)

    def _expire(self) -> None:
        now = self._clock()
        for key, entry in list(self._entries.items()):
            if entry.expires_at <= now:
                self._remove(key)

    async def get(self, key: str) -> bytes | None:
        """Return an unexpired immutable value and refresh its LRU position."""
        self._expire()
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry.value

    async def set(self, key: str, value: bytes, *, ttl_seconds: float) -> None:
        """Replace a value; skip oversized payloads rather than grow unbounded."""
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Cache TTL must be finite and positive")
        if not isinstance(value, bytes):
            raise TypeError("Cache values must be immutable bytes")
        self._expire()
        self._remove(key)
        if len(value) > min(self._max_value_bytes, self._max_bytes):
            return
        while len(self._entries) >= self._max_entries or self._bytes + len(value) > self._max_bytes:
            self._remove(next(iter(self._entries)))
        self._entries[key] = _Entry(value=value, expires_at=self._clock() + ttl_seconds)
        self._bytes += len(value)

    async def delete(self, key: str) -> None:
        """Invalidate one entry; deleting an absent key is harmless."""
        self._remove(key)
