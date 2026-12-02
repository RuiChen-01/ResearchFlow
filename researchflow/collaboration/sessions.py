"""Host-owned run routing for cached MCP interceptors, including child threads.

This is not an authentication mechanism: only trusted Gateway lifecycle code may
bind scopes. Caller JSON must never supply the request's runtime identity.
"""

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any

from researchflow.collaboration.control import ControlFailure


@dataclass(frozen=True)
class RunScope:
    user_id: str
    thread_id: str
    run_id: str
    thread_incarnation: str

    def __post_init__(self):
        if any(
            type(v) is not str or not v.strip() or len(v) > 256
            for v in (
                self.user_id,
                self.thread_id,
                self.run_id,
                self.thread_incarnation,
            )
        ):
            raise ControlFailure("research_run_scope_invalid")

    @classmethod
    def from_runtime(cls, runtime):
        context = getattr(runtime, "context", None)
        if not isinstance(context, Mapping):
            raise ControlFailure("research_run_scope_missing")
        return cls(**{name: context.get(name) for name in cls.__dataclass_fields__})


class RunSessionRouter:
    """Look up each call at execution time; never bind cached tools to one run.

    The host must finish/cancel and join delegated work before leaving bind().
    Removing a scope blocks new calls; it cannot cancel calls already executing.
    """

    def __init__(self):
        self._lock = RLock()
        self._sessions: dict[RunScope, Any] = {}

    @contextmanager
    def bind(self, scope: RunScope, session):
        with self._lock:
            if scope in self._sessions or any(
                s is session for s in self._sessions.values()
            ):
                raise ControlFailure("research_run_already_bound")
            self._sessions[scope] = session
        try:
            yield session
        finally:
            with self._lock:
                del self._sessions[scope]

    async def intercept(self, request, handler):
        runtime = getattr(request, "runtime", None)
        if runtime is None:
            from langgraph.runtime import get_runtime

            try:
                runtime = get_runtime()
            except Exception:
                raise ControlFailure("research_run_scope_missing") from None
        scope = RunScope.from_runtime(runtime)
        return await self.resolve(scope).intercept(request, handler)

    def resolve(self, scope):
        with self._lock:
            session = self._sessions.get(scope)
        if session is None:
            raise ControlFailure("research_run_not_bound")
        return session
