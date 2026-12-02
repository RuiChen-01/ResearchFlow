"""Stage 4.1: typed task records and conservative native-run snapshot projection."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_validator

from researchflow.research.publication import read_json
from researchflow.schemas import ContractModel

Count = Annotated[int, Field(strict=True, ge=0)]
Label = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Commit = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Status = Literal["pending", "running", "success", "waiting_for_input", "error", "timeout", "interrupted"]


class ReportedUsage(ContractModel):
    """Native counters, potentially defaulted to zero; not verified supplier usage."""

    total_input_tokens: Count | None = None
    total_output_tokens: Count | None = None
    total_tokens: Count | None = None
    llm_call_count: Count | None = None
    lead_agent_tokens: Count | None = None
    subagent_tokens: Count | None = None
    middleware_tokens: Count | None = None


class TaskRecord(ContractModel):
    """One run, not one thread; unknown metrics remain null until reconciled."""

    schema_version: Literal[1] = 1
    case_id: Label
    variant: Label
    repeat_index: Count
    run_id: Identifier
    thread_id: Identifier
    trace_id: Identifier | None = None
    status: Status
    commit: Commit
    model_name: Identifier | None = None
    model_name_source: Literal["host_assembly"] | None = None
    config_hash: Digest | None = None
    assembly_version: Digest | None = None
    source_payload_sha256: Digest
    reported_usage: ReportedUsage
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_tokens: Count | None = None
    tool_calls: Count | None = None
    failed_tool_calls: Count | None = None
    retry_count: Count | None = None
    duration_ms: Count | None = None
    duration_boundary: Literal["client_submit_to_terminal_monotonic"] | None = None
    estimated_cost: Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)] | None = None
    currency: Literal["CNY", "USD"] | None = None
    pricing_source: str | None = None
    citation_validity: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    citation_method: str | None = None
    task_completion: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None = None
    completion_method: str | None = None
    collection_scope: Literal["native_run_snapshot_unreconciled"] = "native_run_snapshot_unreconciled"

    @model_validator(mode="after")
    def validate_relationships(self) -> Self:
        if self.cached_tokens is not None and (self.input_tokens is None or self.cached_tokens > self.input_tokens):
            raise ValueError("Cache reads must be a subset of known input tokens")
        if self.failed_tool_calls is not None and (self.tool_calls is None or self.failed_tool_calls > self.tool_calls):
            raise ValueError("Failed tool count must be a subset of known tool calls")
        for fields in [
            ("model_name", "model_name_source"),
            ("duration_ms", "duration_boundary"),
            ("estimated_cost", "currency", "pricing_source"),
            ("citation_validity", "citation_method"),
            ("task_completion", "completion_method"),
        ]:
            present = [getattr(self, field) is not None for field in fields]
            if any(present) and not all(present):
                raise ValueError("Values require their provenance/method fields")
            if any(isinstance(getattr(self, field), str) and not getattr(self, field).strip() for field in fields):
                raise ValueError("Provenance/method fields cannot be blank")
        return self


def project_run(run: dict, *, case_id: str, variant: str, repeat_index: int, commit: str) -> TaskRecord:
    """Whitelist native identifiers/counters; never export kwargs, prompts or errors."""
    if not isinstance(run, dict):
        raise ValueError("Native run must be an object")
    metadata = run.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Invalid native metadata")
    assembly = metadata.get("deerflow_assembly_evidence") or {}
    if not isinstance(assembly, dict):
        raise ValueError("Invalid assembly evidence")
    if assembly and (assembly.get("run_id") != run.get("run_id") or assembly.get("thread_id") != run.get("thread_id")):
        raise ValueError("Assembly evidence belongs to another run")
    model = assembly.get("model")
    return TaskRecord(
        case_id=case_id,
        variant=variant,
        repeat_index=repeat_index,
        commit=commit,
        run_id=run["run_id"],
        thread_id=run["thread_id"],
        status=run["status"],
        trace_id=metadata.get("deerflow_trace_id"),
        model_name=model,
        model_name_source="host_assembly" if model is not None else None,
        assembly_version=assembly.get("version"),
        source_payload_sha256=hashlib.sha256(json.dumps(run, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest(),
        reported_usage=ReportedUsage.model_validate({key: run[key] for key in ReportedUsage.model_fields if key in run}),
    )


def main() -> None:
    """Emit a conservative record from a saved run; no service or model access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--repeat-index", type=int, default=0)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    try:
        record = project_run(read_json(args.run), case_id=args.case_id, variant=args.variant, repeat_index=args.repeat_index, commit=args.commit)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        print('{"status":"invalid_snapshot"}')
        print("Unable to project the saved run; verify contract and identifiers.", file=sys.stderr)
        raise SystemExit(2) from None
    print(record.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
