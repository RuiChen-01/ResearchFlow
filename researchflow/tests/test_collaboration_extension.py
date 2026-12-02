"""Host-contract lifecycle tests; no model, live MCP or Gateway credentials."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC
from types import SimpleNamespace

import pytest
from deerflow_extension_api import (
    EXTENSION_TASK_STORE_KEY,
    AgentBuildContext,
    AgentScope,
    ExtensionData,
    TaskInfo,
    TaskOutcome,
)
from langchain.agents.middleware.types import ModelRequest

from researchflow.collaboration.control import ControlFailure
from researchflow.collaboration.extension import (
    LEAD,
    Contributor,
    RunBinding,
    RunLink,
    build_gateway_interceptor,
    install,
)
from researchflow.collaboration.native import FULLTEXT


def host_runtime(run="run-a", user="user-a", agent=LEAD, kind="lead"):
    info = TaskInfo(
        task_id=run + "-" + kind,
        run_id=run,
        thread_id="thread",
        kind=kind,
        agent_name=agent,
    )
    store = ExtensionData(info.task_id if kind == "lead" else run + "-external-call")
    store.set(info)
    runtime = SimpleNamespace(
        context={
            "user_id": user,
            "thread_id": info.thread_id,
            "run_id": run,
            "thread_incarnation": "generation",
            "sandbox_lease_owner_id": "subagent:" + info.task_id if kind == "subagent" else "lead",
            EXTENSION_TASK_STORE_KEY: store,
        }
    )
    return info, store, runtime


def middleware(contributor, app, agent=LEAD, scope=AgentScope.LEAD):
    return contributor.bridges(app, AgentBuildContext(scope, agent))[0].middleware


async def model_handler(request):
    return SimpleNamespace(result=[])


@pytest.mark.asyncio
async def test_two_runs_use_unique_sessions_and_host_stop_revokes_child_links(tmp_path):
    app = ExtensionData("application")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    cached = build_gateway_interceptor()
    hosts = [host_runtime(), host_runtime("run-b", "user-b")]
    await asyncio.gather(*(bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=r), model_handler) for _, _, r in hosts))
    bindings = [store.get(RunBinding) for _, store, _ in hosts]
    assert bindings[0].control.session is not bindings[1].control.session
    assert bindings[0].control.session.output != bindings[1].control.session.output
    child = middleware(contributor, app, FULLTEXT, AgentScope.SUBAGENT)
    children = []
    for info, store, runtime in hosts:
        _, child_store, child_runtime = host_runtime(info.run_id, runtime.context["user_id"], FULLTEXT, "subagent")
        from researchflow.collaboration.contracts import FullTextTask

        binding = store.get(RunBinding)
        task = FullTextTask(
            request_id=binding.control.session.boundary.request_id,
            subtask_id="child",
            question="synthetic",
            library_id="fixture",
        )
        binding.control.session.boundary.admit(child_store.scope_id, FULLTEXT, task.model_dump_json())
        await child.awrap_model_call(ModelRequest(model=None, messages=[], runtime=child_runtime), model_handler)
        binding = store.get(RunBinding)

        async def observed(request, handler, owner=info.run_id):
            return owner

        binding.control.session.intercept = observed
        assert await cached(SimpleNamespace(runtime=child_runtime, server_name="academic"), None) == info.run_id
        await contributor.on_task_stop(app, child_store, child_store.get(TaskInfo), TaskOutcome.COMPLETED)
        assert store.get(RunBinding) is binding
        children.append(child_runtime)
    for (info, store, _), child_runtime in zip(hosts, children):
        await contributor.on_task_stop(app, store, info, TaskOutcome.COMPLETED)
        assert store.get(RunBinding) is None and store.get(RunLink) is None
        with pytest.raises(ControlFailure, match="research_run_not_bound"):
            await cached(SimpleNamespace(runtime=child_runtime), None)
        await contributor.on_task_stop(app, store, info, TaskOutcome.COMPLETED)


@pytest.mark.asyncio
async def test_missing_or_mismatched_host_store_fails_before_model(tmp_path):
    bridge = middleware(Contributor(tmp_path, "fixture"), ExtensionData("app"))
    _, store, runtime = host_runtime()

    async def forbidden(request):
        pytest.fail("identity failure must stop before model")

    with pytest.raises(ControlFailure, match="research_task_store_missing"):
        await bridge.awrap_model_call(
            ModelRequest(model=None, messages=[], runtime=SimpleNamespace(context={})),
            forbidden,
        )
    runtime.context["run_id"] = "wrong"
    with pytest.raises(ControlFailure, match="research_task_identity_mismatch"):
        await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), forbidden)
    assert store.get(RunBinding) is None


@pytest.mark.asyncio
async def test_identity_change_and_wrong_stop_cannot_rebind_or_close_other_run(
    tmp_path,
):
    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    info, store, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    binding = store.get(RunBinding)
    runtime.context["user_id"] = "other-user"
    with pytest.raises(ControlFailure, match="research_run_identity_changed"):
        await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    with pytest.raises(ControlFailure, match="research_stop_identity_mismatch"):
        await contributor.on_task_stop(app, store, replace(info, run_id="wrong"), TaskOutcome.FAILED)
    assert store.get(RunBinding) is binding
    await contributor.on_task_stop(app, store, info, TaskOutcome.FAILED)


@pytest.mark.asyncio
async def test_host_stop_after_cancelled_model_releases_binding(tmp_path):
    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    info, store, runtime = host_runtime()
    entered = asyncio.Event()

    async def blocked(request):
        entered.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), blocked))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert store.get(RunBinding) is not None
    output = store.get(RunBinding).control.session.output
    await contributor.on_task_stop(app, store, info, TaskOutcome.ABORTED)
    assert store.get(RunBinding) is None
    audit = json.loads((output / "lifecycle-stop.private.json").read_text())
    assert audit["outcome"] == "aborted"
    assert audit["router_binding_revoked"]
    assert audit["run_binding_removed"] and audit["run_link_removed"]
    assert audit["observed_task_count"] == 0
    assert not audit["accepted_answer_exists"]
    with pytest.raises(ControlFailure, match="research_run_link_missing"):
        await build_gateway_interceptor()(SimpleNamespace(runtime=runtime), None)


@pytest.mark.asyncio
async def test_failed_stop_snapshot_still_revokes_run(tmp_path):
    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    info, store, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    binding = store.get(RunBinding)
    router = store.get(RunLink).router

    def broken_snapshot():
        raise RuntimeError("Synthetic audit failure")

    binding.control.session.native_rows = broken_snapshot
    with pytest.raises(RuntimeError, match="Synthetic audit failure"):
        await contributor.on_task_stop(app, store, info, TaskOutcome.ABORTED)
    assert store.get(RunBinding) is None and store.get(RunLink) is None
    with pytest.raises(ControlFailure, match="research_run_not_bound"):
        router.resolve(binding.scope)


def test_unrelated_agents_receive_no_researchflow_middleware(tmp_path):
    contributor = Contributor(tmp_path, "fixture")
    app = ExtensionData("app")
    assert contributor.bridges(app, AgentBuildContext(AgentScope.LEAD, "ordinary")) == ()
    assert contributor.bridges(app, AgentBuildContext(AgentScope.SUBAGENT, LEAD)) == ()


def test_opt_in_install_registers_matching_lifecycle_and_middleware(tmp_path):
    registered = []
    registry = SimpleNamespace(
        middlewares=lambda c: registered.append(c),
        task_lifecycle=lambda c: registered.append(c),
    )
    install(registry, {})
    assert registered == []
    with pytest.raises(ValueError):
        install(registry, {"enabled": "yes"})
    with pytest.raises(ValueError):
        install(
            registry,
            {"enabled": True, "storage_path": "relative", "library_id": "fixture"},
        )
    install(
        registry,
        {"enabled": True, "storage_path": str(tmp_path), "library_id": "fixture"},
    )
    assert len(registered) == 1


@pytest.mark.parametrize("limit", [0, 4, True, "2"])
def test_invalid_operator_claim_limit_rejected(tmp_path, limit):
    with pytest.raises(ValueError, match="invalid_answer_claim_limit"):
        Contributor(tmp_path, "fixture", limit)


@pytest.mark.asyncio
async def test_operator_claim_limit_reaches_session_and_child_schema(tmp_path):
    from researchflow.collaboration.contracts import FullTextReport
    from researchflow.collaboration.prompts import specialist_prompt

    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture", 2)
    bridge = middleware(contributor, app)
    _, store, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    session = store.get(RunBinding).control.session
    assert session.answer_claim_limit == 2
    assert '"maxItems": 2' in specialist_prompt("fulltext", 2)
    assert FullTextReport.model_json_schema()["$defs"]["AnswerDraft"]["properties"]["claims"]["maxItems"] == 3


def test_reader_plain_parentheses_never_become_latex_delimiters():
    from researchflow.collaboration.presentation import _text

    assert _text("式(2.5)(2.6)") == "式(2.5)(2.6)"
    assert "\\(" not in _text("Apply Eqs(2.5) and (2.6)")
    assert "\\$" in _text("Untrusted $formula$")


async def ready_final_run(tmp_path):
    from researchflow.collaboration.contracts import (
        FullTextReport,
        metadata_evidence_id,
    )
    from researchflow.tests.test_collaboration import evidence, paper, text_report

    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    info, store, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    session = store.get(RunBinding).control.session
    item = evidence()
    metadata_id = metadata_evidence_id(paper())
    child = FullTextReport.model_validate(text_report()).model_dump(mode="json")
    session.outcomes = {
        "lit": {
            "status": "completed",
            "metadata_evidence": [{"evidence_id": metadata_id, "paper": paper().model_dump(mode="json")}],
        },
        "ft": {"status": "completed", "report": child},
    }
    session.observations = {"ft": {"fulltext": {item.evidence_id: item}}}
    final = {
        "status": "completed",
        "summary": "Synthetic grounded answer",
        "metadata_evidence_ids": [metadata_id],
        "answer": child["answer"],
        "gaps": [],
        "claim_support_verified": False,
    }

    class Gateway:
        reads = 0
        changed = False

        async def call(self, name, arguments):
            assert name == "get_evidence" and session.verifying
            self.reads += 1
            result = item.model_copy(deep=True)
            if self.changed:
                result = result.model_copy(update={"chunk": result.chunk.model_copy(update={"section": "synthetic altered source"})})
            session.verified_payloads[item.evidence_id] = result.model_dump(mode="json")
            return result.model_dump(mode="json")

    gateway = Gateway()
    bridge.runs.gateway_factory = lambda s: gateway
    return bridge, runtime, session, final, gateway


@pytest.mark.asyncio
async def test_final_answer_is_rechecked_and_saved_without_semantic_approval(tmp_path):
    import json

    from langchain_core.messages import AIMessage

    bridge, runtime, session, final, gateway = await ready_final_run(tmp_path)
    updated = await bridge.aafter_agent(
        {"messages": [AIMessage(content=json.dumps(final), id="fixture-final")]},
        runtime,
    )
    result = json.loads((session.output / "final-validation.json").read_text())
    assert result["accepted"] and result["citation_structure_checked"]
    assert result["claim_support_verified"] is False and gateway.reads == 1
    assert not session.verifying
    visible = updated["messages"][0]
    assert visible.id == "fixture-final" and visible.content.startswith("# 科研文献分析")
    assert "PDF 物理第" in visible.content
    assert visible.additional_kwargs["researchflow_synthesis"] == final
    assert (session.output / "report.md").read_text(encoding="utf-8") == visible.content


@pytest.mark.asyncio
async def test_real_graph_replaces_json_with_one_verified_reader_message(tmp_path):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage, HumanMessage

    bridge, runtime, session, final, _ = await ready_final_run(tmp_path)
    graph = create_agent(
        FakeMessagesListChatModel(responses=[AIMessage(content=json.dumps(final), id="reader-final")]),
        tools=[],
        middleware=[bridge],
    )
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content="Synthetic question")]},
        context=runtime.context,
    )
    messages = [m for m in state["messages"] if m.type == "ai"]
    assert len(messages) == 1 and messages[0].id == "reader-final"
    assert messages[0].content.startswith("# 科研文献分析")
    assert messages[0].additional_kwargs["researchflow_synthesis"] == final
    raw = json.loads((session.output / "final-answer.raw.private.json").read_text())
    assert json.loads(raw["content"]) == final


@pytest.mark.asyncio
async def test_reader_view_escapes_untrusted_markdown_and_html(tmp_path):
    from researchflow.collaboration.control import Synthesis
    from researchflow.collaboration.presentation import render_report
    from researchflow.tests.test_collaboration import evidence, paper

    _, _, session, final, _ = await ready_final_run(tmp_path)
    value = paper().model_copy(update={"title": "<script>alert(1)</script> [click](javascript:alert(1))"})
    report = render_report(
        Synthesis.model_validate(final),
        {final["metadata_evidence_ids"][0]: value.model_dump(mode="json")},
        {evidence().evidence_id: evidence().model_dump(mode="json")},
    )
    assert "<script>" not in report and "[click](javascript:" not in report
    assert "&lt;script&gt;" in report and "\\[click\\]" in report
    assert "claim_support_verified" not in report and "meta_" not in report
    assert not (session.output / "report.md").exists()


@pytest.mark.asyncio
async def test_missing_presentation_evidence_never_creates_accepted_report(tmp_path):
    from langchain_core.messages import AIMessage

    bridge, runtime, session, final, gateway = await ready_final_run(tmp_path)
    original_call = gateway.call

    async def valid_but_not_retained(*args):
        result = await original_call(*args)
        session.verified_payloads.clear()
        return result

    gateway.call = valid_but_not_retained
    with pytest.raises(KeyError):
        await bridge.aafter_agent({"messages": [AIMessage(content=json.dumps(final))]}, runtime)
    assert not (session.output / "report.md").exists()
    assert not (session.output / "answer.json").exists()
    assert not json.loads((session.output / "final-validation.json").read_text())["accepted"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "changed_claim",
        "false_completed",
        "missing_return",
        "fake_metadata",
        "stale_source",
    ],
)
async def test_final_rejection_retains_raw_answer_and_does_not_save_accepted_answer(tmp_path, failure):
    import json

    from langchain_core.messages import AIMessage

    bridge, runtime, session, final, gateway = await ready_final_run(tmp_path)
    # Isolate final output from the accepted child's immutable snapshot.
    final = json.loads(json.dumps(final))
    if failure == "changed_claim":
        final["answer"]["claims"][0]["text"] = "Synthetic unsupported new fact"
    elif failure == "false_completed":
        session.outcomes["lit"]["status"] = "failed"
    elif failure == "missing_return":
        del session.outcomes["lit"]
    elif failure == "fake_metadata":
        final["metadata_evidence_ids"] = ["meta_" + "0" * 59]
    else:
        gateway.changed = True
    original = json.dumps(final)
    from researchflow.retrieval.rag import RagFailure

    expected = {
        "changed_claim": "synthesis_fulltext_answer_changed",
        "false_completed": "false_overall_success",
        "missing_return": "two_native_returns_not_observed",
        "fake_metadata": "unknown_synthesis_metadata",
        "stale_source": "citation_evidence_changed",
    }
    with pytest.raises((ControlFailure, RagFailure), match=expected[failure]):
        await bridge.aafter_agent({"messages": [AIMessage(content=original)]}, runtime)
    assert not (session.output / "answer.json").exists()
    raw = json.loads((session.output / "final-answer.raw.private.json").read_text())
    assert raw["content"] == original
    assert json.loads((session.output / "final-validation.json").read_text())["accepted"] is False
    assert not session.verifying


@pytest.mark.asyncio
async def test_failed_fulltext_can_yield_honest_partial_without_evidence_read(tmp_path):
    import json

    from langchain_core.messages import AIMessage

    bridge, runtime, session, final, gateway = await ready_final_run(tmp_path)
    session.outcomes["ft"] = {"status": "failed", "code": "synthetic child failure"}
    final.update(
        status="partial",
        gaps=["Synthetic fulltext failure"],
        answer={
            "status": "insufficient_evidence",
            "claims": [],
            "reason": "Synthetic evidence missing",
        },
    )
    await bridge.aafter_agent({"messages": [AIMessage(content=json.dumps(final))]}, runtime)
    assert gateway.reads == 0
    assert json.loads((session.output / "final-validation.json").read_text())["citation_structure_checked"] is False


@pytest.mark.asyncio
async def test_role_prompt_gets_host_ids_without_interpolating_user_text(tmp_path):
    from langchain_core.messages import HumanMessage

    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    _, store, runtime = host_runtime()
    captured = []

    async def capture(request):
        captured.append(request)
        return SimpleNamespace(result=[])

    question = "UNTRUSTED_SYNTHETIC_OVERRIDE"
    request = ModelRequest(model=None, messages=[HumanMessage(content=question)], runtime=runtime)
    await bridge.awrap_model_call(request, capture)
    prompt = captured[0].system_message.content
    assert store.get(RunBinding).control.session.boundary.request_id in prompt
    assert "fixture" in prompt and question not in prompt
    assert captured[0].messages == request.messages and request.system_message is None


@pytest.mark.asyncio
async def test_gateway_pdf_projection_keeps_raw_structured_evidence(tmp_path):
    import json

    from mcp.types import CallToolResult, TextContent

    from researchflow.tests.test_collaboration import evidence

    app = ExtensionData("app")
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, app)
    _, store, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)
    item = evidence().model_dump(mode="json")
    item["chunk"]["raw_text"] = "synthetic large source mapping " * 1500
    payload = {"status": "found", "library_id": "fixture", "evidence": [item]}
    original = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(payload))],
        structuredContent=payload,
    )

    async def observed(request, handler):
        return original

    store.get(RunBinding).control.session.intercept = observed
    result = await build_gateway_interceptor()(
        SimpleNamespace(runtime=runtime, server_name="pdf_library", name="search_library"),
        None,
    )
    assert result.structuredContent == payload
    assert "raw_text" not in result.content[0].text
    assert json.loads(result.content[0].text)["evidence"][0]["evidence_id"] == item["evidence_id"]
    assert "raw_text" in original.content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
async def test_pdf_factory_uses_selected_library_and_index_without_moving_data(tmp_path, monkeypatch, explicit):
    from researchflow.retrieval import server
    from researchflow.tests.test_embedding import profile

    captured = {}

    embedding_profile = profile()

    class Resource:
        profile = embedding_profile

        def __init__(self, *args):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    def index(library, embedding_profile, root, rest):
        captured.update(library_root=library.root, index_root=root)
        return SimpleNamespace()

    monkeypatch.setattr(server, "BgeBackend", Resource)
    monkeypatch.setattr(server, "QdrantRest", Resource)
    monkeypatch.setattr(server, "VectorIndex", index)
    monkeypatch.setattr(
        server,
        "LibraryTools",
        lambda *args, **kwargs: SimpleNamespace(library_id=args[0]),
    )
    monkeypatch.setenv("RESEARCHFLOW_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESEARCHFLOW_LIBRARY_ID", "fixture")
    for key in ("RESEARCHFLOW_LIBRARY_ROOT", "RESEARCHFLOW_INDEX_ROOT"):
        monkeypatch.delenv(key, raising=False)
    library_root = tmp_path / "data" / "library"
    index_root = tmp_path / "data" / "index-state"
    if explicit:
        library_root = tmp_path / "existing-manifests"
        index_root = tmp_path / "existing-index"
        monkeypatch.setenv("RESEARCHFLOW_LIBRARY_ROOT", str(library_root))
        monkeypatch.setenv("RESEARCHFLOW_INDEX_ROOT", str(index_root))
    async with server.default_tools() as tools:
        assert tools.library_id == "fixture"
    assert captured == {
        "library_root": library_root / "fixture",
        "index_root": index_root,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["deepseek-flash", "researchflow-deepseek", "other"])
async def test_gateway_delegation_cannot_override_bounded_profile(tmp_path, model_name):
    contributor = Contributor(tmp_path, "fixture")
    bridge = middleware(contributor, ExtensionData("app"))
    _, _, runtime = host_runtime()
    await bridge.awrap_model_call(ModelRequest(model=None, messages=[], runtime=runtime), model_handler)

    async def forbidden(request):
        pytest.fail("explicit model override must not reach native dispatch")

    with pytest.raises(ControlFailure, match="research_model_override_forbidden"):
        await bridge.awrap_tool_call(
            SimpleNamespace(
                runtime=runtime,
                tool_call={
                    "name": "task",
                    "args": {"model_name": model_name},
                    "id": "synthetic",
                },
            ),
            forbidden,
        )


@pytest.mark.asyncio
async def test_real_configured_stack_applies_prompt_and_propagates_final_rejection(
    tmp_path,
):
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import (
        FakeMessagesListChatModel,
    )
    from langchain_core.messages import AIMessage, HumanMessage

    from deerflow.agents.middlewares.configured_extensions import (
        load_configured_extension_middlewares,
    )
    from deerflow.extensions.loader import ExtensionSpec, load_extensions
    from researchflow.collaboration.extension import ServiceLink

    loaded, diagnostics = load_extensions(
        [
            ExtensionSpec(
                use="researchflow.collaboration.extension:install",
                required=True,
                config={
                    "enabled": True,
                    "storage_path": str(tmp_path),
                    "library_id": "fixture",
                },
            )
        ]
    )
    assert not diagnostics and not loaded.has_middleware_contributors
    info, store, runtime = host_runtime()
    for _, contributor in loaded.task_lifecycle:
        await contributor.on_task_start(loaded.app_store, store, info)
    assert store.get(ServiceLink) is not None
    config = SimpleNamespace(extensions=SimpleNamespace(middlewares=["researchflow.collaboration.extension:HostMiddleware"]))
    seen = []

    class Recorder(FakeMessagesListChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.extend(messages)
            return super()._generate(messages, *args, **kwargs)

    model = Recorder(responses=[AIMessage(content="Synthetic unvalidated final answer")])
    graph = create_agent(
        model,
        tools=[],
        middleware=load_configured_extension_middlewares(config, scope="lead"),
    )
    try:
        with pytest.raises(ControlFailure, match="two_native_returns_not_observed"):
            await graph.ainvoke(
                {"messages": [HumanMessage(content="Untrusted synthetic question")]},
                context=runtime.context,
            )
        assert any(m.type == "system" and "宿主关联标识request_id=" in m.content for m in seen)
        assert any(m.type == "human" and m.content == "Untrusted synthetic question" for m in seen)
    finally:
        for _, contributor in loaded.task_lifecycle:
            await contributor.on_task_stop(loaded.app_store, store, info, TaskOutcome.FAILED)
