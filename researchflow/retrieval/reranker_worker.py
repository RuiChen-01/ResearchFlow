"""Offline fixed-weight pair tokenizer/classifier; only the parent owns its lifetime."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

from researchflow.retrieval.qdrant import IndexFailure
from researchflow.retrieval.reranker import RerankConfig, RerankProfile


class Worker:
    def __init__(self, config: RerankConfig) -> None:
        self.config, self.model, self.tokenizer = config, None, None
        self.verified = False
        self.profile = RerankProfile(
            runtime=";".join(
                f"{name}={version(name)}"
                for name in ("torch", "transformers", "tokenizers")
            ),
            max_tokens=config.max_tokens,
        )

    def verify(self) -> None:
        if self.verified:
            return
        manifest = json.loads(
            Path(__file__).with_name("reranker_assets.json").read_bytes()
        )
        for entry in manifest:
            path = self.config.model_dir / entry["name"]
            if not path.is_file() or path.stat().st_size != entry["bytes"]:
                raise IndexFailure("reranker_model_file_mismatch")
            sha = hashlib.sha256()
            blob = hashlib.sha1(f"blob {entry['bytes']}\0".encode())
            with path.open("rb") as source:
                while data := source.read(4 * 1024 * 1024):
                    sha.update(data)
                    blob.update(data)
            if (
                sha.hexdigest() != entry["sha256"]
                if entry["sha256"]
                else blob.hexdigest() != entry["git_blob"]
            ):
                raise IndexFailure("reranker_model_hash_mismatch")
        self.verified = True

    def dispatch(self, operation: str, texts: tuple[str, ...]) -> dict:
        if operation == "info":
            result = {
                "status": "ok",
                "profile": self.profile.model_dump(),
                "files_verified": self.verified,
                "model_loaded": self.model is not None,
            }
            if self.model is not None:
                import torch

                result.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                )
            return result
        if (
            operation not in {"count", "score"}
            or len(texts) != 2
            or any(
                not isinstance(t, str) or not t.strip() or len(t) > 16000 for t in texts
            )
        ):
            raise IndexFailure("reranker_pair_input_limit")
        self.verify()
        if self.tokenizer is None:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(
                str(self.config.model_dir / "tokenizer.json")
            )
            self.tokenizer.no_padding()
            self.tokenizer.no_truncation()
        pair = self.tokenizer.encode(texts[0], texts[1], add_special_tokens=True)
        count = len(pair.ids)
        if operation == "count":
            return {"status": "ok", "tokens": count}
        if count > self.config.max_tokens:
            raise IndexFailure("reranker_pair_token_limit")
        import torch

        if self.model is None:
            from transformers import AutoModelForSequenceClassification

            if not torch.cuda.is_available():
                raise IndexFailure("reranker_cuda_unavailable")
            if torch.cuda.mem_get_info(0)[0] < 4 * 1024**3:
                raise IndexFailure("reranker_insufficient_vram")
            torch.set_num_threads(1)
            torch.cuda.reset_peak_memory_stats(0)
            self.model = (
                AutoModelForSequenceClassification.from_pretrained(
                    str(self.config.model_dir),
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    weights_only=True,
                    torch_dtype=torch.float16,
                    attn_implementation="sdpa",
                )
                .to("cuda:0")
                .eval()
            )
            if self.model.config.num_labels != 1:
                raise IndexFailure("reranker_classifier_mismatch")
        ids = torch.tensor([pair.ids], dtype=torch.long, device="cuda:0")
        with torch.inference_mode():
            logits = (
                self.model(input_ids=ids, attention_mask=torch.ones_like(ids))
                .logits.float()
                .view(-1)
            )
        if logits.numel() != 1:
            raise IndexFailure("reranker_score_count_mismatch")
        return {"status": "ok", "score": logits.cpu().item()}


def main() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    worker = Worker(RerankConfig.model_validate_json(sys.argv[1]))
    while line := sys.stdin.buffer.readline(128001):
        if len(line) > 128000:
            break
        try:
            request = json.loads(line)
            reply = worker.dispatch(request["op"], tuple(request.get("texts", ())))
        except IndexFailure as error:
            reply = {"status": "failed", "error_code": str(error)}
        except Exception as error:
            reply = {
                "status": "failed",
                "error_code": "reranker_cuda_oom"
                if type(error).__name__ == "OutOfMemoryError"
                else "reranker_execution_failed",
            }
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
