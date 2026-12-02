"""Local JSON-line worker; tokenize without truncation, load CUDA model only on encode."""

import ctypes
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from researchflow.retrieval.bge import (
    BGE_REVISION,
    BGE_TOKENIZER_SHA256,
    BGE_WEIGHTS_SHA256,
    BgeConfig,
)
from researchflow.retrieval.embedding import EmbeddingInputError, EmbeddingProfile


def available_ram_bytes() -> int:
    """Read the actual host process memory view before allocating model state."""
    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                *[
                    (name, ctypes.c_ulonglong)
                    for name in [
                        "total_phys",
                        "avail_phys",
                        "total_page",
                        "avail_page",
                        "total_virtual",
                        "avail_virtual",
                        "avail_extended",
                    ]
                ],
            ]

        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError("memory query failed")
        return state.avail_phys
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def verify_file(path: Path, expected_size: int, expected_hash: str) -> None:
    if not path.is_file() or path.stat().st_size != expected_size:
        raise EmbeddingInputError("model_file_size_mismatch")
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        while raw := handle.read(4 * 1024 * 1024):
            checksum.update(raw)
    if checksum.hexdigest() != expected_hash:
        raise EmbeddingInputError("model_file_hash_mismatch")


class Worker:
    def __init__(self, config: BgeConfig) -> None:
        self.config = config
        self.model = None
        self.tokenizer = None
        self.files_verified = False
        versions = {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "tokenizers"]
        }
        self.profile = EmbeddingProfile(
            model_id="BAAI/bge-m3",
            model_revision=BGE_REVISION,
            weights_sha256=BGE_WEIGHTS_SHA256,
            tokenizer_sha256=BGE_TOKENIZER_SHA256,
            runtime="pytorch-transformers",
            runtime_version=";".join(f"{n}={v}" for n, v in versions.items()),
            dimensions=1024,
            max_tokens=config.max_tokens,
            pooling="cls",
            inference_dtype="float16",
            device="cuda:0",
            query_prefix="",
            passage_prefix="",
        )

    def _verify_files(self) -> None:
        if self.files_verified:
            return
        verify_file(
            self.config.model_dir / "pytorch_model.bin", 2271145830, BGE_WEIGHTS_SHA256
        )
        verify_file(
            self.config.model_dir / "tokenizer.json", 17098108, BGE_TOKENIZER_SHA256
        )
        for name, size, blob in [
            ("config.json", 687, "e6eda1c72da8f9dc30fdd9b69c73d35af3b7a7ad"),
            ("1_Pooling/config.json", 191, "9bd85925f325e25246d94c4918dc02ab98f2a1b7"),
            ("tokenizer_config.json", 444, "dc69ac559dcba2694012009aaa108c614541789a"),
        ]:
            data = (self.config.model_dir / name).read_bytes()
            if (
                len(data) != size
                or hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() != blob
            ):
                raise EmbeddingInputError("model_config_hash_mismatch")
        pooling = json.loads(
            (self.config.model_dir / "1_Pooling/config.json").read_text()
        )
        model_config = json.loads((self.config.model_dir / "config.json").read_text())
        if (
            not pooling.get("pooling_mode_cls_token")
            or pooling.get("pooling_mode_mean_tokens")
            or model_config.get("hidden_size") != 1024
            or model_config.get("pad_token_id") != 1
        ):
            raise EmbeddingInputError("model_config_mismatch")
        self.files_verified = True

    def _tokenize(self, texts: tuple[str, ...]):
        self._verify_files()
        if self.tokenizer is None:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(
                str(self.config.model_dir / "tokenizer.json")
            )
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
        return self.tokenizer.encode_batch(list(texts), add_special_tokens=True)

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        if (
            self.config.enforce_ram_preflight
            and available_ram_bytes() < self.config.min_available_ram_bytes
        ):
            raise EmbeddingInputError("insufficient_available_ram")
        import torch
        from transformers import AutoModel

        if not torch.cuda.is_available():
            raise EmbeddingInputError("cuda_unavailable")
        if torch.cuda.mem_get_info(0)[0] < self.config.min_available_vram_bytes:
            raise EmbeddingInputError("insufficient_available_vram")
        torch.set_num_threads(1)
        torch.cuda.reset_peak_memory_stats(0)
        self.model = (
            AutoModel.from_pretrained(
                str(self.config.model_dir),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=False,
                weights_only=True,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .to("cuda:0")
            .eval()
        )

    def dispatch(self, operation: str, texts: tuple[str, ...]) -> dict:
        if operation == "info":
            result = {
                "status": "ok",
                "profile": self.profile.model_dump(mode="json"),
                "model_loaded": self.model is not None,
                "available_ram_bytes": available_ram_bytes(),
            }
            if self.model is not None:
                import torch

                result.update(
                    gpu_name=torch.cuda.get_device_name(0),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                )
            return result
        if operation not in {"count", "encode"}:
            raise EmbeddingInputError("unsupported_worker_operation")
        if len(texts) != 1 or any(
            not isinstance(text, str) or not text.strip() or len(text) > 16000
            for text in texts
        ):
            raise EmbeddingInputError("bge_batch_or_input_limit")
        encoded = self._tokenize(texts)
        counts = [len(item.ids) for item in encoded]
        if operation == "count":
            return {"status": "ok", "counts": counts}
        if any(count > self.config.max_tokens for count in counts):
            raise EmbeddingInputError("token_limit_exceeded_rechunk_required")
        self._ensure_model()
        import torch
        import torch.nn.functional as functional

        ids = torch.tensor(
            [item.ids for item in encoded], dtype=torch.long, device="cuda:0"
        )
        mask = torch.ones_like(ids)
        with torch.inference_mode():
            output = self.model(input_ids=ids, attention_mask=mask)
            vector = functional.normalize(
                output.last_hidden_state[:, 0].float(), p=2, dim=1
            )
        return {"status": "ok", "vectors": vector.cpu().tolist()}


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    config = BgeConfig.model_validate_json(sys.argv[1])
    worker = Worker(config)
    while True:
        line = sys.stdin.buffer.readline(128 * 1024 + 1)
        if not line:
            break
        if len(line) > 128 * 1024:
            break
        try:
            request = json.loads(line)
            result = worker.dispatch(request["op"], tuple(request.get("texts", ())))
        except EmbeddingInputError as exc:
            result = {"status": "failed", "error_code": str(exc)}
        except Exception as exc:
            # No source text, host paths or exception details in the protocol.
            code = (
                "cuda_out_of_memory"
                if type(exc).__name__ == "OutOfMemoryError"
                else "bge_execution_failed"
            )
            result = {"status": "failed", "error_code": code}
        print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
