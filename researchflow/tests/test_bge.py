"""BGE integrity and real process lifecycle; all inference here is synthetic."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from researchflow.retrieval.bge import (
    BGE_REVISION,
    BGE_TOKENIZER_SHA256,
    BGE_WEIGHTS_SHA256,
    BgeBackend,
    BgeConfig,
)
from researchflow.retrieval.bge_worker import Worker, verify_file
from researchflow.retrieval.embedding import (
    EmbeddingInputError,
    EmbeddingPipeline,
    EmbeddingProfile,
)


def bge_profile(**changes) -> EmbeddingProfile:
    return EmbeddingProfile.model_validate(
        {
            "model_id": "BAAI/bge-m3",
            "model_revision": BGE_REVISION,
            "weights_sha256": BGE_WEIGHTS_SHA256,
            "tokenizer_sha256": BGE_TOKENIZER_SHA256,
            "runtime": "synthetic-lifecycle-test",
            "runtime_version": "1",
            "dimensions": 1024,
            "pooling": "cls",
            "inference_dtype": "float16",
            "device": "cuda:0",
            "query_prefix": "",
            "passage_prefix": "",
            **changes,
        }
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"pooling": "attention-mask-mean"},
        {"query_prefix": "query: "},
        {"passage_prefix": "passage: "},
        {"dimensions": 384},
    ],
)
def test_bge_requires_matching_preprocessing(changes) -> None:
    with pytest.raises(ValidationError):
        bge_profile(**changes)


def test_precision_and_device_change_vector_space() -> None:
    assert (
        bge_profile().fingerprint != bge_profile(inference_dtype="float32").fingerprint
    )
    assert bge_profile().fingerprint != bge_profile(device="cpu").fingerprint


def test_resource_limit_cannot_silently_be_lowered() -> None:
    with pytest.raises(ValidationError):
        BgeConfig(min_available_ram_bytes=1)
    with pytest.raises(ValidationError):
        BgeConfig(max_tokens=8192)


def test_file_integrity(tmp_path: Path) -> None:
    path = tmp_path / "fixture.bin"
    path.write_bytes(b"synthetic")
    verify_file(path, 9, hashlib.sha256(b"synthetic").hexdigest())
    with pytest.raises(EmbeddingInputError, match="size_mismatch"):
        verify_file(path, 10, "0" * 64)
    with pytest.raises(EmbeddingInputError, match="hash_mismatch"):
        verify_file(path, 9, "0" * 64)


def test_ram_guard_precedes_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = object.__new__(Worker)
    worker.config = BgeConfig(enforce_ram_preflight=True)
    worker.model = None
    monkeypatch.setattr(
        "researchflow.retrieval.bge_worker.available_ram_bytes", lambda: 0
    )
    with pytest.raises(EmbeddingInputError, match="insufficient_available_ram"):
        worker._ensure_model()
    assert worker.model is None


def test_token_count_has_no_model_load_and_overflow_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    worker = object.__new__(Worker)
    worker.config = BgeConfig()
    worker.model = None
    monkeypatch.setattr(
        worker, "_tokenize", lambda texts: [SimpleNamespace(ids=list(range(513)))]
    )
    assert worker.dispatch("count", ("synthetic",))["counts"] == [513]
    with pytest.raises(EmbeddingInputError, match="token_limit_exceeded"):
        worker.dispatch("encode", ("synthetic",))
    assert worker.model is None


@pytest.mark.parametrize("texts", [(), ("one", "two"), ("",), ("x" * 16001,)])
def test_worker_input_limits(texts) -> None:
    worker = object.__new__(Worker)
    worker.config = BgeConfig()
    with pytest.raises(EmbeddingInputError, match="bge_batch_or_input_limit"):
        worker.dispatch("count", texts)


def fake_launch(monkeypatch: pytest.MonkeyPatch, behavior: str):
    """Real child process, simulated protocol responses; no model runtime import."""
    original = asyncio.create_subprocess_exec
    processes = []
    profile = bge_profile().model_dump(mode="json")
    script = f"""import json,sys,time
profile=json.loads({json.dumps(json.dumps(profile))})
for line in sys.stdin:
 request=json.loads(line)
 op=request['op']
 if op=='info': result={{'status':'ok','profile':profile,'model_loaded':False}}
 elif op=='count': result={{'status':'ok','counts':[5]}}
 elif {behavior!r}=='sleep':
  time.sleep(60)
  result={{'status':'ok','vectors':[[1.0]+[0.0]*1023]}}
 elif {behavior!r}=='resource': result={{'status':'failed','error_code':'insufficient_available_ram'}}
 else: result={{'status':'ok','vectors':[[1.0]+[0.0]*1023]}}
 print(json.dumps(result),flush=True)
"""

    async def launch(*args, **kwargs):
        process = await original(args[0], "-B", "-c", script, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    return processes


@pytest.mark.asyncio
async def test_context_protocol_and_query_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processes = fake_launch(monkeypatch, "normal")
    async with BgeBackend() as backend:
        result = await EmbeddingPipeline(backend.profile, backend).embed_query(
            "synthetic query"
        )
        assert (
            result.status == "embedded"
            and len(result.values) == 1024
            and result.token_count == 5
        )
    assert processes[0].returncode is not None
    with pytest.raises(EmbeddingInputError, match="not_running"):
        await backend.count_tokens(("text",))


@pytest.mark.asyncio
async def test_resource_failure_has_no_vector_and_reaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processes = fake_launch(monkeypatch, "resource")
    async with BgeBackend() as backend:
        result = await EmbeddingPipeline(backend.profile, backend).embed_query(
            "fixture"
        )
        assert (
            result.status == "failed"
            and result.error_code == "insufficient_available_ram"
        )
        assert not result.values
        assert processes[0].returncode is not None


@pytest.mark.asyncio
async def test_native_worker_timeout_reaps(monkeypatch: pytest.MonkeyPatch) -> None:
    processes = fake_launch(monkeypatch, "sleep")
    async with BgeBackend() as backend:
        backend.config = backend.config.model_copy(
            update={"request_timeout_seconds": 0.05}
        )
        with pytest.raises(TimeoutError):
            await backend.encode(("fixture",))
        assert processes[0].returncode is not None


@pytest.mark.asyncio
async def test_native_worker_cancel_reaps(monkeypatch: pytest.MonkeyPatch) -> None:
    processes = fake_launch(monkeypatch, "sleep")
    async with BgeBackend() as backend:
        task = asyncio.create_task(backend.encode(("fixture",)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert processes[0].returncode is not None


@pytest.mark.asyncio
async def test_empty_query_never_calls_backend() -> None:
    result = await EmbeddingPipeline(bge_profile(), BgeBackend()).embed_query(" ")
    assert result.error_code == "empty_query"


def test_ram_preflight_optout_requires_explicit_boolean() -> None:
    assert BgeConfig().enforce_ram_preflight is False
    assert BgeConfig(enforce_ram_preflight=True).enforce_ram_preflight is True
    assert BgeConfig(enforce_ram_preflight=False).enforce_ram_preflight is False
    with pytest.raises(ValidationError):
        BgeConfig(enforce_ram_preflight="false")
