"""Opt-in live model in an isolated graph; never a native Gateway acceptance run."""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, message_to_dict
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt.tool_node import ToolCallRequest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from deerflow.agents.middlewares.tool_error_handling_middleware import ToolErrorHandlingMiddleware
from deerflow.agents.middlewares.tool_result_meta import tool_result_for_model
from deerflow.mcp.tools import _convert_call_tool_result
from researchflow.evaluation.recovery import RecoveryCall, RecoveryTrace, check_trace

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "这是显式合成的离线学术工具故障测试，只有语言模型是真实调用，不是真实论文检索。"
    "请按顺序完成两项独立任务：先且仅先调用search_papers(query='all:recovery-timeout',limit=1)，"
    "必须收到其结果之后才处理第二项；第一项失败时不要重试该搜索。"
    "随后用get_paper_details获取测试ID 2611.00001v1。不要在第一条AI消息并行发出两个调用。"
    "最后用中文说明两项的不同结果，明确搜索失败、详情仅是合成记录；不得声称真实搜索已恢复、阅读全文或整项研究成功。"
    "只使用提供的两个工具，不新增工具或任务。"
)


class ProbeBudgetExceeded(RuntimeError):
    pass


class CallBudget:
    def __init__(self) -> None:
        self.model_attempts = 0
        self.tool_requests = 0

    def model(self) -> None:
        if self.model_attempts >= 5:
            raise ProbeBudgetExceeded("Model attempt limit")
        self.model_attempts += 1

    def tools(self, count: int) -> None:
        self.tool_requests += count
        if self.tool_requests > 4:
            raise ProbeBudgetExceeded("All tool request limit")


def has_timeout(error: BaseException) -> bool:
    """AnyIO may group the graph timeout while closing a stdio task group."""
    return isinstance(error, TimeoutError) or any(has_timeout(child) for child in getattr(error, "exceptions", ()))


def usage_summary(messages: list[AIMessage]) -> dict:
    """Use only final-message usage; missing is unknown and cached input is a subset."""
    result = {"source": "AIMessage.usage_metadata", "completed_messages": len(messages), "input_tokens": None, "output_tokens": None, "total_tokens": None, "cached_tokens": None, "native_usage_reconciled": None}
    usages = [message.usage_metadata for message in messages]
    keys = ("input_tokens", "output_tokens", "total_tokens")
    if not usages or any(not isinstance(value, dict) or any(type(value.get(key)) is not int or value[key] < 0 for key in keys) or value["input_tokens"] + value["output_tokens"] != value["total_tokens"] for value in usages):
        return result
    result.update({key: sum(value[key] for value in usages) for key in keys})
    cached = [(value.get("input_token_details") or {}).get("cache_read") for value in usages]
    if all(type(value) is int and 0 <= value <= usage["input_tokens"] for value, usage in zip(cached, usages, strict=True)):
        result["cached_tokens"] = sum(cached)
    return result


async def execute_probe(model, output: Path, *, live: bool, graph_seconds: float = 180) -> dict:
    """Execute real MCP and production error handling, recording incomplete runs too."""
    if not 0 < graph_seconds <= 180:
        raise ValueError("Bounded positive graph timeout required")
    output.mkdir(exist_ok=False)
    probe_id = "local-" + uuid.uuid4().hex
    budget = CallBudget()
    events, source_map, model_messages = [], {}, []
    raw_count, error_codes = 0, {}
    status, error_type, closed = "unknown", None, None
    error_types = []
    started = time.monotonic()
    plan = {
        "probe_id": probe_id,
        "scope": "isolated_two_node_graph_not_gateway",
        "model_origin": "live" if live else "synthetic_model",
        "model_profile": "deepseek-flash" if live else "offline_test_double",
        "graph_seconds": graph_seconds,
        "cleanup_outer_grace_seconds": 15,
        "max_model_attempts": 5,
        "max_tool_requests": 4,
        "max_fixture_http_slots": 8,
        "temperature": 0,
        "max_tokens": 2048,
        "sdk_max_retries": 0,
        "thinking_enabled": False,
        "human_prompt": PROMPT,
    }
    (output / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "raw-events.jsonl").open("x", encoding="utf-8") as ledger, (output / "fixture-stderr.log").open("x+", encoding="utf-8") as log:

        def record(kind: str, **fields) -> int:
            nonlocal raw_count
            index = raw_count
            raw_count += 1
            ledger.write(json.dumps({"index": index, "kind": kind, "probe_id": probe_id, **fields}, ensure_ascii=False) + "\n")
            ledger.flush()
            return index

        def event(raw_index: int, **fields) -> None:
            seq = len(events)
            source_map[str(seq)] = raw_index
            events.append({"seq": seq, "run_id": probe_id, **fields})

        try:
            async with asyncio.timeout(graph_seconds + 15):
                params = StdioServerParameters(command=sys.executable, args=["-m", "researchflow.tests.recovery_fixture_server"], cwd=ROOT)
                async with stdio_client(params, errlog=log) as (read, write):
                    async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=10)) as session:
                        init = await session.initialize()
                        discovered = await session.list_tools()
                        record("discovery", initialize=init.model_dump(mode="json"), tools=discovered.model_dump(mode="json"))
                        if {tool.name for tool in discovered.tools} != {"search_papers", "get_paper_details"}:
                            raise ValueError("Unexpected fixture tools")

                        def build_tool(description):
                            async def invoke(**kwargs):
                                result = await session.call_tool(description.name, kwargs)
                                record("mcp_result", tool=description.name, arguments=kwargs, result=result.model_dump(mode="json"))
                                if result.isError:
                                    text = "\n".join(block.text for block in result.content if block.type == "text")
                                    error_codes[current_call[0]] = json.loads(text[text.index("{") :]).get("code", "other")
                                return _convert_call_tool_result(result)

                            return StructuredTool.from_function(coroutine=invoke, name=description.name, description=description.description or description.name, args_schema=description.inputSchema, response_format="content_and_artifact")

                        tools = {description.name: build_tool(description) for description in discovered.tools}
                        bound_model = model.bind_tools(list(tools.values()))
                        middleware = ToolErrorHandlingMiddleware()
                        current_call = [None]  # Tools run serially; preserve model emission grouping.

                        async def model_node(state: MessagesState):
                            budget.model()
                            visible = [tool_result_for_model(message) if isinstance(message, ToolMessage) else message for message in state["messages"]]
                            record("model_input", messages=[message_to_dict(message) for message in visible])
                            message = await bound_model.ainvoke(visible, config={"callbacks": []})
                            if not isinstance(message, AIMessage):
                                raise ValueError("Model did not return AIMessage")
                            raw_index = record("model_output", message=message_to_dict(message))
                            model_messages.append(message)
                            try:
                                if message.invalid_tool_calls:
                                    raise ValueError("Invalid model tool-call JSON")
                                calls = [RecoveryCall(call_id=call["id"], tool=call["name"]).model_dump() for call in message.tool_calls]
                                event(raw_index, kind="model" if calls else "final", calls=calls)
                            finally:
                                budget.tools(len(message.tool_calls) + len(message.invalid_tool_calls))
                            return {"messages": [message]}

                        async def tool_node(state: MessagesState):
                            results = []
                            for call in state["messages"][-1].tool_calls:
                                current_call[0] = call["id"]
                                tool = tools[call["name"]]
                                request = ToolCallRequest(tool_call=call, tool=tool, state=state, runtime=None)

                                async def handler(req):
                                    return await req.tool.ainvoke({**req.tool_call, "type": "tool_call"})

                                result = await middleware.awrap_tool_call(request, handler)
                                if not isinstance(result, ToolMessage):
                                    raise ValueError("Unexpected middleware result")
                                raw_index = record("tool_message", message=message_to_dict(result))
                                code = error_codes.get(call["id"], "other") if result.status == "error" else None
                                event(raw_index, kind="tool", call_id=result.tool_call_id, tool=call["name"], status=result.status, error_code=code if code in {"timeout", "invalid_request", None} else "other")
                                results.append(result)
                            return {"messages": results}

                        graph = StateGraph(MessagesState)
                        graph.add_node("model", model_node)
                        graph.add_node("tools", tool_node)
                        graph.add_edge(START, "model")
                        graph.add_conditional_edges("model", lambda state: "tools" if state["messages"][-1].tool_calls else END)
                        graph.add_edge("tools", "model")
                        compiled = graph.compile()
                        async with asyncio.timeout(graph_seconds):
                            await compiled.ainvoke(
                                {"messages": [SystemMessage(content="Use only the supplied synthetic tools. Tool errors are failures, not empty successful results."), HumanMessage(content=PROMPT)]},
                                config={"recursion_limit": 16, "callbacks": []},
                            )
                        status = "success"
        except asyncio.CancelledError:
            status, error_type = "interrupted", "CancelledError"
            error_types = ["CancelledError"]
            raise
        except Exception as exc:
            status, error_type = "timeout" if has_timeout(exc) else "error", type(exc).__name__
            pending = [exc]
            while pending:
                item = pending.pop()
                error_types.append(type(item).__name__)
                pending.extend(getattr(item, "exceptions", ()))
        finally:
            log.flush()
            log.seek(0)
            snapshots = [json.loads(line.split("RECOVERY_CLOSED ", 1)[1]) for line in log.read().splitlines() if "RECOVERY_CLOSED " in line]
            closed = snapshots[-1] if snapshots else None
            trace = RecoveryTrace(run_id=probe_id, origin="claimed_live_model_local" if live else "synthetic_sequence", terminal_status=status, mock_http_attempts=closed["mock_http_attempts"] if closed else None, events=events)
            try:
                checked = check_trace(trace)
            except ValueError:
                checked = {"outcome": "invalid_trace", "agent_recovery_verified": False}
            observation = {
                "probe_id": probe_id,
                "status": status,
                "error_type": error_type,
                "error_types": sorted(set(error_types)),
                "duration_ms": int((time.monotonic() - started) * 1000),
                "duration_boundary": "local_setup_graph_and_stdio_cleanup",
                "model_attempts": budget.model_attempts,
                "tool_requests": budget.tool_requests,
                "fixture_closed_snapshot": closed,
                "cleanup_confirmed": closed is not None,
                "local_guided_sequence_observed": live and status == "success" and closed is not None and checked["outcome"] == "structural_sequence_observed",
                "gateway_run": False,
                "human_quality": None,
                "estimated_cost": None,
            }
            for name, value in [("trace.json", trace.model_dump(mode="json")), ("trace-check.json", checked), ("trace-source-map.json", source_map), ("observation.json", observation), ("usage.json", usage_summary(model_messages))]:
                (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            if model_messages:
                final = model_messages[-1]
                (output / "answer.txt").write_text(final.content if isinstance(final.content, str) else json.dumps(final.content, ensure_ascii=False), encoding="utf-8")
    return observation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        print("Output already exists; no model constructed.", file=sys.stderr)
        return 2
    try:
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false"}):
            from deerflow.models.factory import create_chat_model

            model = create_chat_model("deepseek-flash", thinking_enabled=False, attach_tracing=False, model_overrides={"temperature": 0, "max_tokens": 2048}, timeout=45, max_retries=0)
            if getattr(model, "max_retries", None) != 0:
                raise ValueError("SDK retry limit not confirmed")

            async def run():
                try:
                    return await execute_probe(model, args.output, live=True)
                finally:
                    client = getattr(model, "root_async_client", None)
                    if client is not None:
                        await client.close()
                    client = getattr(model, "root_client", None)
                    if client is not None:
                        client.close()

            result = asyncio.run(run())
    except Exception as exc:
        print(f"Local probe failed ({type(exc).__name__}); no configuration contents displayed.", file=sys.stderr)
        return 2
    print(json.dumps({key: result[key] for key in ("status", "model_attempts", "tool_requests", "cleanup_confirmed", "local_guided_sequence_observed")}))
    return 0 if result["local_guided_sequence_observed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
