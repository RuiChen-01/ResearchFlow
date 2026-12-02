"""Opt-in host lifecycle bridge; production activation is a separate step."""

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from deerflow_extension_api import (
    AgentScope,
    MiddlewarePlacement,
    Placement,
    TaskInfo,
    extension,
    task_store_from_runtime,
)
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import SystemMessage

from researchflow.collaboration.control import ControlFailure, overlap_seconds
from researchflow.collaboration.native import FULLTEXT, LITERATURE
from researchflow.collaboration.runtime import (
    LeadControl,
    ResearchSession,
    EvidenceGateway,
    validate_synthesis,
)
from researchflow.collaboration.prompts import lead_prompt, specialist_prompt
from researchflow.collaboration.sessions import RunScope, RunSessionRouter

LEAD = "researchflow-lead"


@dataclass(frozen=True)
class RunLink:
    router: RunSessionRouter


@dataclass(frozen=True)
class ServiceLink:
    runs: object


@dataclass
class RunBinding:
    scope: RunScope
    control: LeadControl
    lease: object


class ResearchRuns:
    def __init__(self, storage_root, library_id, answer_claim_limit=3):
        if type(answer_claim_limit) is not int or not 1 <= answer_claim_limit <= 3:
            raise ValueError("invalid_answer_claim_limit")
        self.storage_root = storage_root
        self.library_id = library_id
        self.answer_claim_limit = answer_claim_limit
        self.router = RunSessionRouter()
        self.gateway_factory = HostEvidenceGateway

    def create(self, scope):
        # Host identity is hashed, never used directly as a filesystem path.
        key = hashlib.sha256(
            json.dumps(vars(scope), sort_keys=True).encode()
        ).hexdigest()
        output = self.storage_root / key
        output.mkdir(parents=True, exist_ok=False)
        session = ResearchSession(key[:32], self.library_id, output)
        session.answer_claim_limit = self.answer_claim_limit
        return session


class HostEvidenceGateway:
    """Lazy host MCP lookup; existing transport auth remains in force."""

    def __init__(self, session):
        self.session = session
        self.gateway = None

    async def call(self, name, arguments):
        if self.gateway is None:
            from deerflow.mcp.cache import initialize_mcp_tools

            self.gateway = EvidenceGateway(self.session, await initialize_mcp_tools())
        return await self.gateway.call(name, arguments)


class RunBridge(AgentMiddleware):
    def __init__(self, runs, agent_name, scope):
        self.runs, self.agent_name, self.agent_scope = runs, agent_name, scope

    async def binding(self, runtime):
        store = task_store_from_runtime(runtime)
        if store is None:
            raise ControlFailure("research_task_store_missing")
        info = store.get(TaskInfo)
        scope = RunScope.from_runtime(runtime)
        expected_kind = "lead" if self.agent_scope == AgentScope.LEAD else "subagent"
        if info is None or (
            info.kind,
            info.agent_name,
            info.run_id,
            info.thread_id,
        ) != (expected_kind, self.agent_name, scope.run_id, scope.thread_id):
            raise ControlFailure("research_task_identity_mismatch")
        if expected_kind == "subagent":
            session = self.runs.router.resolve(scope)
            # Retain host objects before terminal registry cleanup, including
            # children cancelled during their first model call, before any MCP.
            session.observe_native()
            task = session.boundary.tasks.get(store.scope_id)
            role = "literature" if self.agent_name == LITERATURE else "fulltext"
            if (
                task is None
                or task.role != role
                or runtime.context.get("sandbox_lease_owner_id")
                != f"subagent:{info.task_id}"
            ):
                raise ControlFailure("research_child_identity_mismatch")
            store.set(RunLink(self.runs.router))
            return None
        if store.scope_id != info.task_id:
            raise ControlFailure("research_task_identity_mismatch")
        current = store.get(RunBinding)
        if current is not None:
            if current.scope != scope:
                raise ControlFailure("research_run_identity_changed")
            return current
        session = await asyncio.to_thread(self.runs.create, scope)
        lease = self.runs.router.bind(scope, session)
        lease.__enter__()
        current = RunBinding(scope, LeadControl(session), lease)
        store.set(current)
        store.set(RunLink(self.runs.router))
        return current

    async def awrap_model_call(self, request, handler):
        binding = await self.binding(request.runtime)
        prompt = (
            lead_prompt(binding.control.session)
            if binding is not None
            else specialist_prompt(
                "literature" if self.agent_name == LITERATURE else "fulltext",
                self.runs.router.resolve(
                    RunScope.from_runtime(request.runtime)
                ).answer_claim_limit,
            )
        )
        # These roles are opt-in operator profiles; never interpolate user state.
        request = request.override(system_message=SystemMessage(content=prompt))
        if binding is None:
            return await handler(request)
        return await binding.control.awrap_model_call(request, handler)

    async def awrap_tool_call(self, request, handler):
        binding = await self.binding(request.runtime)
        if binding is None:
            return await handler(request)
        if request.tool_call["args"].get("model_name") is not None:
            raise ControlFailure("research_model_override_forbidden")
        return await binding.control.awrap_tool_call(request, handler)

    async def aafter_agent(self, state, runtime):
        if self.agent_scope != AgentScope.LEAD:
            return None
        binding = await self.binding(runtime)
        session = binding.control.session
        messages = state.get("messages", [])
        final = messages[-1] if messages else None
        raw = {
            "type": getattr(final, "type", None),
            "content": getattr(final, "content", None),
            "tool_calls": getattr(final, "tool_calls", None),
        }

        def write(name, payload):
            (session.output / name).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        await asyncio.to_thread(write, "final-answer.raw.private.json", raw)
        try:
            synthesis = await validate_synthesis(
                session,
                final,
                self.runs.gateway_factory(session),
                preserve_child_answer=True,
            )
            from researchflow.collaboration.presentation import render_report

            metadata = {
                item["evidence_id"]: item["paper"]
                for outcome in session.outcomes.values()
                for item in outcome.get("metadata_evidence", [])
            }
            report = render_report(synthesis, metadata, session.verified_payloads)
            await asyncio.to_thread(
                (session.output / "report.md").write_text, report, encoding="utf-8"
            )
            await asyncio.to_thread(
                write, "answer.json", synthesis.model_dump(mode="json")
            )
            await asyncio.to_thread(
                write,
                "final-validation.json",
                {
                    "accepted": True,
                    "research_status": synthesis.status,
                    "citation_structure_checked": synthesis.answer.status == "answered",
                    "claim_support_verified": False,
                },
            )
        except BaseException as error:
            await asyncio.to_thread(
                write,
                "final-validation.json",
                {
                    "accepted": False,
                    "error_type": type(error).__name__,
                    "claim_support_verified": False,
                },
            )
            raise
        finally:
            session.observe_native()
            rows = session.native_rows()
            await asyncio.to_thread(
                write,
                "run-audit.private.json",
                {
                    "run_id": binding.scope.run_id,
                    "thread_id": binding.scope.thread_id,
                    "thread_incarnation": binding.scope.thread_incarnation,
                    "native_tasks": rows,
                    "native_overlap_seconds": overlap_seconds(rows),
                    "outcomes": session.outcomes,
                    "events": session.events,
                    "validation_calls": session.validation_calls,
                },
            )
        return {
            "messages": [
                final.model_copy(
                    update={
                        "content": report,
                        "additional_kwargs": {
                            **final.additional_kwargs,
                            "researchflow_synthesis": synthesis.model_dump(mode="json"),
                            "researchflow_validation": {
                                "accepted": True,
                                "claim_support_verified": False,
                            },
                        },
                    }
                )
            ]
        }


class HostMiddleware(AgentMiddleware):
    """Trusted configured middleware, never an observational plugin wrapper."""

    def bridge(self, runtime):
        store = task_store_from_runtime(runtime)
        if store is None:
            return None
        info = store.get(TaskInfo)
        if info is None or info.agent_name not in (LEAD, LITERATURE, FULLTEXT):
            return None
        link = store.get(ServiceLink)
        if link is None:
            raise ControlFailure("research_service_link_missing")
        scope = AgentScope.LEAD if info.kind == "lead" else AgentScope.SUBAGENT
        return RunBridge(link.runs, info.agent_name, scope)

    async def awrap_model_call(self, request, handler):
        bridge = self.bridge(request.runtime)
        return (
            await bridge.awrap_model_call(request, handler)
            if bridge
            else await handler(request)
        )

    async def awrap_tool_call(self, request, handler):
        bridge = self.bridge(request.runtime)
        return (
            await bridge.awrap_tool_call(request, handler)
            if bridge
            else await handler(request)
        )

    async def aafter_agent(self, state, runtime):
        bridge = self.bridge(runtime)
        return await bridge.aafter_agent(state, runtime) if bridge else None


class Contributor:
    def __init__(self, storage_root, library_id, answer_claim_limit=3):
        if type(answer_claim_limit) is not int or not 1 <= answer_claim_limit <= 3:
            raise ValueError("invalid_answer_claim_limit")
        self.storage_root, self.library_id = storage_root, library_id
        self.answer_claim_limit = answer_claim_limit

    def bridges(self, app_store, ctx):
        if not (
            (ctx.scope == AgentScope.LEAD and ctx.agent_name == LEAD)
            or (
                ctx.scope == AgentScope.SUBAGENT
                and ctx.agent_name in (LITERATURE, FULLTEXT)
            )
        ):
            return ()
        runs = app_store.get_or_init(
            ResearchRuns,
            lambda: ResearchRuns(
                self.storage_root, self.library_id, self.answer_claim_limit
            ),
        )
        return (
            MiddlewarePlacement(
                RunBridge(runs, ctx.agent_name, ctx.scope),
                Placement.STANDARD,
                ctx.scope,
            ),
        )

    async def on_task_start(self, app_store, task_store, info):
        if info.agent_name in (LEAD, LITERATURE, FULLTEXT):
            runs = app_store.get_or_init(
                ResearchRuns,
                lambda: ResearchRuns(
                    self.storage_root, self.library_id, self.answer_claim_limit
                ),
            )
            task_store.set(ServiceLink(runs))

    async def on_task_stop(self, app_store, task_store, info, outcome):
        if info.kind != "lead":
            return
        binding = task_store.get(RunBinding)
        if binding is None:
            return
        if (info.agent_name, info.run_id, info.thread_id, task_store.scope_id) != (
            LEAD,
            binding.scope.run_id,
            binding.scope.thread_id,
            info.task_id,
        ):
            raise ControlFailure("research_stop_identity_mismatch")
        session = binding.control.session
        router = app_store.get(ResearchRuns).router
        try:
            rows = session.native_rows()
        finally:
            # Audit failures must never leave an ended run reachable.
            binding.lease.__exit__(None, None, None)
            task_store.remove(RunBinding)
            task_store.remove(RunLink)
        stop = getattr(info, "stop", None)
        audit = {
            "run_id": binding.scope.run_id,
            "thread_id": binding.scope.thread_id,
            "outcome": str(outcome),
            "host_status": getattr(stop, "status", None),
            "declared_task_count": len(session.boundary.tasks),
            "observed_task_count": len(rows),
            "native_tasks": rows,
            "native_overlap_seconds": overlap_seconds(rows),
            "run_binding_removed": task_store.get(RunBinding) is None,
            "run_link_removed": task_store.get(RunLink) is None,
            "events": session.events,
            "accepted_answer_exists": (session.output / "answer.json").exists(),
        }
        try:
            router.resolve(binding.scope)
        except ControlFailure as error:
            if str(error) != "research_run_not_bound":
                raise
            audit["router_binding_revoked"] = True
        else:
            audit["router_binding_revoked"] = False
        await asyncio.to_thread(
            (session.output / "lifecycle-stop.private.json").write_text,
            json.dumps(audit, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_gateway_interceptor():
    """Cached callback finds the host-owned task store on every invocation."""

    async def intercept(request, handler):
        runtime = getattr(request, "runtime", None)
        if runtime is None:
            from langgraph.runtime import get_runtime

            try:
                runtime = get_runtime()
            except Exception:
                raise ControlFailure("research_task_store_missing") from None
        store = task_store_from_runtime(runtime)
        link = store.get(RunLink) if store is not None else None
        if link is None:
            raise ControlFailure("research_run_link_missing")
        response = await link.router.intercept(request, handler)
        if request.server_name == "pdf_library" and not response.isError:
            from researchflow.retrieval.model_view import model_evidence_view

            response = model_evidence_view(response, request.name)
        return response

    return intercept


@extension(api="0.2.11", name="researchflow")
def install(registry, config):
    if type(config.get("enabled", False)) is not bool:
        raise ValueError("researchflow_enabled_must_be_boolean")
    if not config.get("enabled", False):
        return
    root = Path(config.get("storage_path", ""))
    library_id = config.get("library_id")
    from researchflow.collaboration.contracts import FullTextTask

    FullTextTask(
        request_id="configuration",
        subtask_id="library",
        question="configuration",
        library_id=library_id,
    )
    if not root.is_absolute():
        raise ValueError("researchflow_absolute_storage_required")
    contributor = Contributor(root, library_id, config.get("answer_claim_limit", 3))
    registry.task_lifecycle(contributor)
