"""Structural recovery trace checks; caller-supplied traces are not authenticated."""

import argparse
import json
import sys
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from researchflow.evaluation.review import read_bound
from researchflow.observability.records import Identifier
from researchflow.schemas import ContractModel

Sequence = Annotated[int, Field(strict=True, ge=0)]
Tool = Literal["search_papers", "get_paper_details"]


class RecoveryCall(ContractModel):
    call_id: Identifier
    tool: Tool


class RecoveryEvent(ContractModel):
    seq: Sequence
    run_id: Identifier
    kind: Literal["model", "tool", "final"]
    calls: list[RecoveryCall] = Field(default_factory=list, max_length=8)
    call_id: Identifier | None = None
    tool: Tool | None = None
    status: Literal["success", "error"] | None = None
    error_code: Literal["timeout", "invalid_request", "other"] | None = None

    @model_validator(mode="after")
    def event_shape(self) -> Self:
        if self.kind == "tool":
            if self.calls or self.call_id is None or self.tool is None or self.status is None or (self.status == "success" and self.error_code is not None):
                raise ValueError("Tool result fields inconsistent")
        elif any(value is not None for value in (self.call_id, self.tool, self.status, self.error_code)) or (self.kind == "final" and self.calls):
            raise ValueError("Model/final fields inconsistent")
        return self


class RecoveryTrace(ContractModel):
    schema_version: Literal[1] = 1
    run_id: Identifier
    origin: Literal["synthetic_sequence", "claimed_live_model_local"]
    terminal_status: Literal["success", "error", "timeout", "interrupted", "unknown"]
    mock_http_attempts: Annotated[int, Field(strict=True, ge=0, le=1000)] | None = None
    events: list[RecoveryEvent] = Field(max_length=128)


def check_trace(trace: RecoveryTrace) -> dict:
    """Require a new model turn after a matched timeout before accepting a sequence."""
    requests: dict[str, tuple[RecoveryCall, int]] = {}
    results: dict[str, RecoveryEvent] = {}
    last_seq, final_seq = -1, None
    for event in trace.events:
        if event.run_id != trace.run_id or event.seq <= last_seq or final_seq is not None:
            raise ValueError("Cross-run, unordered, duplicate or post-final event")
        last_seq = event.seq
        if event.kind == "model":
            for call in event.calls:
                if call.call_id in requests:
                    raise ValueError("Duplicate tool request ID")
                requests[call.call_id] = (call, event.seq)
        elif event.kind == "tool":
            request = requests.get(event.call_id)
            if request is None or event.call_id in results or request[0].tool != event.tool:
                raise ValueError("Unmatched/duplicate/mismatched tool result")
            results[event.call_id] = event
        else:
            final_seq = event.seq
    errors = [event for event in results.values() if event.status == "error" and event.tool == "search_papers" and event.error_code == "timeout"]
    candidates = []
    for error in errors:
        for call_id, (call, emitted_seq) in requests.items():
            result = results.get(call_id)
            if call.tool == "get_paper_details" and emitted_seq > error.seq and result is not None and result.status == "success":
                candidates.append({"error_call_id": error.call_id, "error_seq": error.seq, "new_model_seq": emitted_seq, "success_call_id": call_id, "success_seq": result.seq})
    missing = len(requests) - len(results)
    over_budget = len(requests) > 4 or (trace.mock_http_attempts is not None and trace.mock_http_attempts > 8)
    if over_budget:
        outcome = "budget_exceeded"
    elif missing or trace.mock_http_attempts is None or final_seq is None:
        outcome = "telemetry_incomplete"
    elif not errors:
        outcome = "fault_not_triggered"
    elif trace.terminal_status != "success":
        outcome = "run_not_success"
    elif not candidates:
        outcome = "no_post_error_continuation"
    else:
        outcome = "structural_sequence_observed"
    return {
        "schema_version": 1,
        "run_id": trace.run_id,
        "origin": trace.origin,
        "outcome": outcome,
        "tool_requests": len(requests),
        "tool_results": len(results),
        "missing_tool_results": missing,
        "timeout_errors": len(errors),
        "mock_http_attempts": trace.mock_http_attempts,
        "candidate_sequences": candidates,
        "terminal_status": trace.terminal_status,
        "trace_authenticity_verified": False,
        "agent_recovery_verified": False,
        "answer_semantics_verified": False,
        "human_quality": None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        payload, digest = read_bound(args.trace)
        trace = RecoveryTrace.model_validate(payload)
        result = {**check_trace(trace), "input_file_sha256": digest}
        with args.output.open("x", encoding="utf-8") as target:
            target.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError, TypeError, KeyError):
        print("Invalid recovery trace/output; no input contents displayed.", file=sys.stderr)
        return 2
    print(json.dumps({"outcome": result["outcome"], "agent_recovery_verified": False}))
    return 0 if result["outcome"] == "structural_sequence_observed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
