"""Research validation around the native SDK/task tool, with observable lifecycle."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from researchflow.collaboration.contracts import (
    DelegationPlan,
    FullTextTask,
    LiteratureReport,
    validate_report,
)
from researchflow.collaboration.control import (
    ControlFailure,
    Synthesis,
    TaskBoundary,
    answer_policy_schema,
    overlap_seconds,
    parse_document,
    sum_usage,
)
from researchflow.collaboration.native import LEAD_PROMPT
from researchflow.retrieval.evidence import FullTextEvidence, LibrarySearchResult
from researchflow.retrieval.rag import RagBudget, usage_summary, verify_draft
from researchflow.schemas import PaperDetailsResult, PaperSearchResult

_active: ContextVar["ResearchSession | None"] = ContextVar(
    "researchflow_session", default=None
)


class ResearchSession:
    """One isolated process run; native worker loop and caller share a locked journal."""

    answer_claim_limit = 3

    def validate_answer_policy(self, answer) -> None:
        if len(answer.claims) > self.answer_claim_limit:
            raise ControlFailure("answer_claim_limit")

    def __init__(self, request_id: str, library_id: str, output: Path) -> None:
        self.boundary = TaskBoundary(request_id, library_id)
        self.output = output
        self.native: dict[str, Any] = {}
        self.observations: dict[str, dict[str, Any]] = {}
        self.outcomes: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._sequence = 0
        self.verifying = False
        self.validation_calls = 0
        self.verified_payloads: dict[str, dict] = {}

    def event(self, kind: str, **data: Any) -> None:
        with self._lock:
            self.events.append(
                {"event": kind, "monotonic_seconds": time.perf_counter(), **data}
            )

    def observe_native(self) -> None:
        from deerflow.subagents.executor import list_background_tasks

        with self._lock:
            for result in list_background_tasks():
                if result.external_task_id in self.boundary.tasks:
                    self.native[result.external_task_id] = result

    def native_rows(self) -> list[dict[str, Any]]:
        self.observe_native()
        with self._lock:
            return [
                {
                    "provider_tool_call_id": call_id,
                    "native_task_id": result.task_id,
                    "trace_id": result.trace_id,
                    "native_status": result.status.value,
                    "started_at": result.started_at.isoformat()
                    if result.started_at
                    else None,
                    "completed_at": result.completed_at.isoformat()
                    if result.completed_at
                    else None,
                    "execution_cleanup_done": result.execution_done_event.is_set(),
                    "child_graph_run_id": None,
                    "model_usage_records": [
                        dict(r) for r in (result.token_usage_records or [])
                    ],
                }
                for call_id, result in self.native.items()
            ]

    async def capture(
        self, server: str, name: str, arguments: dict, result: Any, call_id: str | None
    ) -> dict:
        if getattr(result, "isError", False) or not isinstance(
            getattr(result, "structuredContent", None), dict
        ):
            raise ControlFailure("mcp_operation_failed")
        payload = result.structuredContent
        if len(json.dumps(payload).encode()) > 128000:
            raise ControlFailure("mcp_response_budget")
        with self._lock:
            self._sequence += 1
            path = self.output / f"tool-{self._sequence:02d}-{server}-{name}.json"
        raw = json.dumps(
            {
                "server": server,
                "name": name,
                "arguments": arguments,
                "structured_payload": payload,
            },
            ensure_ascii=False,
            indent=2,
        ).encode()
        await asyncio.to_thread(path.write_bytes, raw)
        self.event(
            "tool_response",
            server=server,
            tool=name,
            provider_tool_call_id=call_id,
            path=str(path),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        if call_id is None:
            item = FullTextEvidence.model_validate(payload)
            self.verified_payloads[item.evidence_id] = payload
            return payload
        with self._lock:
            observed = self.observations[call_id]
            if server == "academic":
                papers = (
                    PaperSearchResult.model_validate(payload).data
                    if name == "search_papers"
                    else [PaperDetailsResult.model_validate(payload).data]
                )
                observed["metadata"].extend(papers)
            elif name == "search_library":
                found = LibrarySearchResult.model_validate(payload)
                if (
                    found.library_id != self.boundary.library_id
                    or sum(len(e.chunk.text) for e in found.evidence) > 6000
                ):
                    raise ControlFailure("child_context_scope")
                observed["fulltext"].update({e.evidence_id: e for e in found.evidence})
                if (
                    len(observed["fulltext"]) > 10
                    or sum(len(e.chunk.text) for e in observed["fulltext"].values())
                    > 12000
                ):
                    raise ControlFailure("child_context_budget")
            else:
                item = FullTextEvidence.model_validate(payload)
                previous = observed["fulltext"].get(item.evidence_id)
                if previous is None or previous.chunk != item.chunk:
                    raise ControlFailure("child_evidence_changed")
        return payload

    async def intercept(self, request: Any, handler: Any) -> Any:
        server, name, arguments = request.server_name, request.name, dict(request.args)
        call_id = None
        try:
            if self.verifying:
                if (
                    server != "pdf_library"
                    or name != "get_evidence"
                    or self.validation_calls >= 6
                ):
                    raise ControlFailure("verification_scope_or_budget")
                self.validation_calls += 1
                if arguments.get("library_id") != self.boundary.library_id:
                    raise ControlFailure("verification_library")
            else:
                runtime = getattr(request, "runtime", None)
                if runtime is None:
                    from langgraph.runtime import get_runtime

                    runtime = get_runtime()
                context = getattr(runtime, "context", None) or {}
                owner = context.get("sandbox_lease_owner_id", "")
                if not isinstance(owner, str) or not owner.startswith("subagent:"):
                    raise ControlFailure("missing_native_task_context")
                from deerflow.subagents.executor import get_background_task_result

                result = get_background_task_result(owner.removeprefix("subagent:"))
                if result is None:
                    raise ControlFailure("missing_native_task")
                call_id = result.external_task_id
                with self._lock:
                    self.native[call_id] = result
                    known = set(self.observations.get(call_id, {}).get("fulltext", {}))
                    self.boundary.admit_tool(call_id, server, name, arguments, known)
            self.event(
                "tool_started",
                server=server,
                tool=name,
                arguments=arguments,
                provider_tool_call_id=call_id,
            )
            async with asyncio.timeout(125):
                response = await handler(request)
            await self.capture(server, name, arguments, response, call_id)
            return response
        except BaseException as error:
            if call_id in self.observations:
                self.observations[call_id]["tool_failed"] = True
            self.event(
                "tool_cancelled"
                if isinstance(error, asyncio.CancelledError)
                else "tool_failed",
                server=server,
                tool=name,
                provider_tool_call_id=call_id,
                code=str(error)
                if isinstance(error, ControlFailure)
                else type(error).__name__,
            )
            raise

    async def accept_native_return(self, call_id: str, original: Command) -> Command:
        self.observe_native()
        result = self.native.get(call_id)
        observed = self.observations[call_id]
        status = result.status.value if result is not None else "unknown"
        outcome: dict[str, Any] = {
            "status": "failed",
            "native_status": status,
            "code": "missing_native_result",
        }
        if result is None:
            # The native task tool may remove terminal registry entries before
            # returning. Only its matching structured receipt preserves status;
            # display text and missing successful reports cannot certify success.
            receipts = [
                message
                for message in original.update.get("messages", [])
                if isinstance(message, ToolMessage)
                and message.name == "task"
                and message.tool_call_id == call_id
            ]
            if len(receipts) == 1:
                terminal = receipts[0].additional_kwargs.get("subagent_status")
                if terminal in ("failed", "timed_out", "cancelled"):
                    status = terminal
                    outcome.update(
                        native_status=terminal,
                        code=f"native_{terminal}",
                        native_status_source="host_tool_message",
                        native_result_available=False,
                    )
        if result is not None:
            raw_path = self.output / f"child-{result.task_id}.json"
            raw = {
                "native_task_id": result.task_id,
                "external_task_id": result.external_task_id,
                "status": status,
                "result": result.result,
                "error": result.error,
                "ai_messages": (result.ai_messages or []),
                "usage_records": (result.token_usage_records or []),
            }
            await asyncio.to_thread(
                raw_path.write_text,
                json.dumps(raw, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            outcome.update(native_task_id=result.task_id, code=f"native_{status}")
            if status == "completed":
                try:
                    document, normalized = parse_document(result.result)
                    if normalized:
                        self.event("json_fence_removed", provider_tool_call_id=call_id)
                    report = validate_report(
                        self.boundary.tasks[call_id],
                        document,
                        metadata=tuple(observed["metadata"]),
                        fulltext=tuple(observed["fulltext"].values()),
                    )
                    if isinstance(self.boundary.tasks[call_id], FullTextTask):
                        self.validate_answer_policy(report.answer)
                    if observed["tool_failed"]:
                        raise ControlFailure("child_had_tool_failure")
                    if not self.boundary.calls[call_id]["total"]:
                        raise ControlFailure("child_retrieval_not_observed")
                    outcome.update(
                        status=report.status,
                        code=None,
                        report=report.model_dump(mode="json"),
                    )
                    if isinstance(report, LiteratureReport):
                        outcome["metadata_evidence"] = [
                            r.model_dump(mode="json") for r in report.evidence_records()
                        ]
                except (ValueError, TypeError, ControlFailure) as error:
                    outcome["code"] = (
                        str(error)
                        if isinstance(error, ControlFailure)
                        else "child_report_rejected"
                    )
        self.outcomes[call_id] = outcome
        self.event(
            "delegation_returned",
            provider_tool_call_id=call_id,
            status=outcome["status"],
            native_status=status,
        )
        update = dict(original.update)
        update["messages"] = [
            m.model_copy(update={"content": json.dumps(outcome, ensure_ascii=False)})
            if isinstance(m, ToolMessage)
            and m.name == "task"
            and m.tool_call_id == call_id
            else m
            for m in update["messages"]
        ]
        return Command(update=update)


def build_interceptor() -> Any:
    """MCP extension hook, installed only in the owned runner's temporary config."""
    session = _active.get()
    if session is None:
        raise RuntimeError("research session must be installed before discovery")
    return session.intercept


@contextmanager
def installed_session(session: ResearchSession):
    if _active.get() is not None:
        raise RuntimeError("research session already installed in this context")
    token = _active.set(session)
    try:
        yield
    finally:
        _active.reset(token)


class LeadControl(AgentMiddleware):
    def __init__(self, session: ResearchSession) -> None:
        self.session = session
        self.model_calls = 0
        self.messages: list[AIMessage] = []

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        if self.model_calls >= 4:
            raise ControlFailure("lead_model_budget")
        self.model_calls += 1
        response = await handler(request)
        self.messages.extend(m for m in response.result if isinstance(m, AIMessage))
        frame = [
            {
                "content": m.content,
                "tool_calls": m.tool_calls,
                "usage": m.usage_metadata,
            }
            for m in response.result
            if isinstance(m, AIMessage)
        ]
        await asyncio.to_thread(
            (
                self.session.output / f"lead-model-{self.model_calls:02d}.json"
            ).write_text,
            json.dumps(frame, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return response

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        if call["name"] != "task":
            raise ControlFailure("lead_only_native_task")
        args = call["args"]
        if (
            args.get("context_mode", "isolated") != "isolated"
            or args.get("acceptance_criteria") not in (None, [])
            or args.get("model_name") not in (None, "deepseek-flash")
        ):
            raise ControlFailure("delegation_options_scope")
        task = self.session.boundary.admit(
            call["id"], args.get("subagent_type"), args.get("prompt", "")
        )
        self.session.observations[call["id"]] = {
            "metadata": [],
            "fulltext": {},
            "tool_failed": False,
        }
        self.session.event(
            "delegation_requested",
            provider_tool_call_id=call["id"],
            task=task.model_dump(mode="json"),
        )
        response = await handler(request)
        if not isinstance(response, Command):
            raise ControlFailure("native_task_return_contract")
        return await self.session.accept_native_return(call["id"], response)


class EvidenceGateway:
    def __init__(self, session: ResearchSession, tools: list[Any]) -> None:
        self.session = session
        self.tool = next(t for t in tools if t.name == "pdf_library_get_evidence")

    async def definitions(self) -> list[dict]:
        return [{"name": "get_evidence", "inputSchema": self.tool.args}]

    async def call(self, name: str, arguments: dict) -> dict:
        if name != "get_evidence":
            raise ControlFailure("verification_tool")
        await self.tool.ainvoke(arguments)
        return self.session.verified_payloads[arguments["evidence_id"]]


async def validate_synthesis(session, final, gateway, *, preserve_child_answer=False):
    """Shared final checks; a valid citation structure is not semantic approval."""
    if len(session.outcomes) != 2:
        raise ControlFailure("two_native_returns_not_observed")
    if (
        not isinstance(final, AIMessage)
        or not isinstance(final.content, str)
        or final.tool_calls
    ):
        raise ControlFailure("missing_lead_synthesis")
    document, normalized = parse_document(final.content)
    if normalized:
        session.event("json_fence_removed", stage="lead")
    synthesis = Synthesis.model_validate(document)
    session.validate_answer_policy(synthesis.answer)
    if (
        any(o["status"] != "completed" for o in session.outcomes.values())
        and synthesis.status == "completed"
    ):
        raise ControlFailure("false_overall_success")
    metadata_ids = {
        e["evidence_id"]
        for o in session.outcomes.values()
        for e in o.get("metadata_evidence", [])
    }
    if not set(synthesis.metadata_evidence_ids).issubset(metadata_ids):
        raise ControlFailure("unknown_synthesis_metadata")
    if synthesis.status == "completed" and not synthesis.metadata_evidence_ids:
        raise ControlFailure("missing_synthesis_metadata")
    if preserve_child_answer and synthesis.answer.status == "answered":
        accepted = [
            o["report"]["answer"]
            for o in session.outcomes.values()
            if o.get("status") in ("completed", "partial")
            and o.get("report", {}).get("role") == "fulltext"
        ]
        if synthesis.answer.model_dump(mode="json") not in accepted:
            raise ControlFailure("synthesis_fulltext_answer_changed")
    retrieved = {
        key: value
        for observation in session.observations.values()
        for key, value in observation["fulltext"].items()
    }
    session.verifying = True
    try:
        await verify_draft(synthesis.answer, retrieved, gateway, RagBudget())
    finally:
        session.verifying = False
    return synthesis


async def run_native_research(
    model: Any,
    app_config: Any,
    tools: list[Any],
    session: ResearchSession,
    question: str,
    *,
    root_run_id: str,
    thread_id: str,
    thread_incarnation: str,
    cancel_fulltext: bool = False,
    seconds: float = 480,
    literature_instructions: str | None = None,
) -> dict:
    """Use the native factory, bound task tool, capacity and lifecycle unchanged."""
    from deerflow.agents import RuntimeFeatures, create_deerflow_agent
    from deerflow.subagents import SubagentRuntime
    from deerflow.subagents.executor import request_cancel_background_task

    if not 0 < seconds <= 600 or not thread_incarnation:
        raise ValueError("bounded research deadline required")
    control = LeadControl(session)
    runtime = SubagentRuntime.from_app_config(app_config)
    prompt = (
        LEAD_PROMPT
        + "\n调用task时prompt必须为独立角色任务JSON。独立的两个任务请在同一响应中发出，使用并行工具调用。"
        + (
            literature_instructions
            if literature_instructions is not None
            else "文献任务max_papers=1，优先直接get_paper_details。"
        )
        + "全文使用英文查询，只查用户给定库。完成两角色回传后不要再次委派。最终只输出Synthesis JSON（不加Markdown），保留实际元数据证据ID、answer引用；任何子任务失败/不足都必须partial并列出gaps。不可把原生completed等同领域报告通过。JSON schema："
        + json.dumps(
            answer_policy_schema(Synthesis, session.answer_claim_limit),
            ensure_ascii=False,
        )
    )
    prompt += (
        "\n任务输入schema："
        + json.dumps(DelegationPlan.model_json_schema(), ensure_ascii=False)
        + "\n计划只用于组织任务，不是最终交付物。第一次响应必须实际调用原生task工具，分别委派两个角色；不要仅在正文输出DelegationPlan JSON后结束。将计划中每个task作为对应task工具的prompt JSON字符串，subagent_type使用researchflow-literature或researchflow-fulltext；不要把整个计划发给一个子Agent。收到两次工具回传后才能输出最终Synthesis JSON。"
    )
    prompt += "\n最终answer只放全文子Agent已验收的answer，原样保留其ev_引用ID、page_number、quote_index，禁止把meta_题录ID放入answer.claims，也禁止给在线摘要编造PDF页码。题录标题/作者/日期可在summary概括，题录来源只列metadata_evidence_ids。两项均completed且全文有答案时status=completed、gaps=[]；DOI/许可并未被用户要求，缺失照实保留即可；claim_support_verified=false单独表达待人工语义审核，不当作本题未完成。不要增加无证据的新结论。"
    prompt += f"\n当前宿主要求answer.claims最多{session.answer_claim_limit}条；超过上限整份答案拒收。不要把全文子报告的一条claim拆分成多条。"
    graph = create_deerflow_agent(
        model,
        system_prompt=prompt,
        name="researchflow-lead",
        features=RuntimeFeatures(
            sandbox=False,
            memory=False,
            subagent=True,
            auto_title=False,
            loop_detection=True,
        ),
        extra_middleware=[control],
        subagent_runtime=runtime,
    )
    started = time.perf_counter()
    finished = asyncio.Event()

    async def monitor() -> None:
        cancelled = False
        while not finished.is_set():
            session.observe_native()
            if cancel_fulltext and not cancelled:
                for call_id, result in list(session.native.items()):
                    if isinstance(
                        session.boundary.tasks[call_id], FullTextTask
                    ) and any(
                        e["event"] == "tool_started"
                        and e.get("provider_tool_call_id") == call_id
                        for e in session.events
                    ):
                        session.event(
                            "controlled_cancel_requested", native_task_id=result.task_id
                        )
                        request_cancel_background_task(result.task_id)
                        cancelled = True
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(monitor())
    final_state = None
    try:
        async with asyncio.timeout(seconds):
            async for kind, payload in graph.astream(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "request_id": session.boundary.request_id,
                                    "library_id": session.boundary.library_id,
                                    "question": question,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    ]
                },
                {
                    "run_id": root_run_id,
                    "configurable": {"thread_id": thread_id},
                    "recursion_limit": 80,
                    "metadata": {
                        "model_name": "deepseek-flash",
                        "available_skills": [],
                        "allowed_subagents": [
                            "researchflow-literature",
                            "researchflow-fulltext",
                        ],
                        "tool_groups": [],
                        "trace_id": session.boundary.request_id,
                        "thread_incarnation": thread_incarnation,
                    },
                },
                context={
                    "thread_id": thread_id,
                    "run_id": root_run_id,
                    "app_config": app_config,
                    "thread_incarnation": thread_incarnation,
                    "__deerflow_thread_incarnation_metadata_guard": True,
                },
                stream_mode=["custom", "values"],
            ):
                session.observe_native()
                if kind == "values":
                    final_state = payload
            if len(session.outcomes) != 2 or final_state is None:
                raise ControlFailure("two_native_returns_not_observed")
            plan = DelegationPlan(
                request_id=session.boundary.request_id,
                question=question,
                tasks=tuple(session.boundary.tasks.values()),
            )
            final = final_state["messages"][-1]
            synthesis = await validate_synthesis(
                session, final, EvidenceGateway(session, tools)
            )
            rows = session.native_rows()
            child_usage = [sum_usage(r["model_usage_records"]) for r in rows]
            lead_usage = usage_summary(control.messages)
            report = {
                "root_run_id": root_run_id,
                "root_run_id_source": "caller-supplied UUID used as actual LangGraph run_id",
                "thread_id": thread_id,
                "thread_incarnation": thread_incarnation,
                "thread_lifecycle_source": "runner-owned fresh ephemeral thread, bound to context and metadata like DeerFlowClient",
                "scope": "native_DeerFlow_SDK_task_delegation_not_Gateway_or_UI",
                "plan": plan.model_dump(mode="json"),
                "synthesis": synthesis.model_dump(mode="json"),
                "native_tasks": rows,
                "native_overlap_seconds": overlap_seconds(rows),
                "outcomes": session.outcomes,
                "events": session.events,
                "lead_model_calls": control.model_calls,
                "tool_counts": session.boundary.calls,
                "validation_calls": session.validation_calls,
                "lead_usage": lead_usage,
                "child_usage": child_usage,
                "total_usage": sum_usage([lead_usage, *child_usage]),
                "usage_scope": "lead completed AIMessage usage + each native child collector once; no aggregate/stream double count",
                "duration_seconds": time.perf_counter() - started,
                "citation_structure_checked": synthesis.answer.status == "answered",
                "claim_support_verified": False,
            }
            return report
    finally:
        finished.set()
        await watcher
        await runtime.stop()
