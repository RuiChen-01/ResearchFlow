"""Reconcile persisted final message pages, never streaming usage or parent rollups."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field

from researchflow.observability.records import Count, Digest, TaskRecord, project_run
from researchflow.research.publication import read_json
from researchflow.schemas import ContractModel

CATEGORIES = ("lead_agent", "subagent", "middleware")
MAX_ROWS = 4000


class Bucket(ContractModel):
    observed_calls: Count
    input_tokens: Count | None = None
    output_tokens: Count | None = None
    cached_tokens: Count | None = None


class ReconciledRecord(TaskRecord):
    """Version 2 keeps version 1 unchanged and adds reconciliation provenance."""

    schema_version: Literal[2] = 2
    collection_scope: Literal["persisted_final_message_reconciliation"] = "persisted_final_message_reconciliation"
    messages_payload_sha256: Digest
    usage_source: Literal["event.metadata.usage"] = "event.metadata.usage"
    usage_reconciled: bool
    tool_counts_reconciled: bool
    observed_calls: Count
    duplicate_calls: Count
    tool_requests: Count
    tool_results: Count
    unmatched_tool_requests: Count
    buckets: dict[str, Bucket]
    findings: list[str] = Field(default_factory=list)


def _count(value: object) -> bool:
    return type(value) is int and value >= 0


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _pages(run: dict, pages: list[dict]) -> tuple[list[dict], bool, list[str]]:
    if not pages or len(pages) > 20:
        raise ValueError("One to twenty persisted message pages required")
    rows: dict[int, dict] = {}
    findings = []
    complete = True
    for index, page in enumerate(pages):
        if not isinstance(page, dict) or type(page.get("has_more")) is not bool or not isinstance(page.get("data"), list):
            raise ValueError("Invalid message page")
        if index < len(pages) - 1 and not page["has_more"]:
            raise ValueError("Pages after a terminal page")
        if index == len(pages) - 1 and page["has_more"]:
            complete = False
            findings.append("pagination_incomplete")
        if len(page["data"]) > 200 or (page["has_more"] and not page["data"]):
            raise ValueError("Invalid bounded page")
        previous = -1
        for row in page["data"]:
            if not isinstance(row, dict) or row.get("run_id") != run["run_id"] or row.get("thread_id") != run["thread_id"]:
                raise ValueError("Message belongs to a different run")
            seq = row.get("seq")
            if not _count(seq) or seq <= previous:
                raise ValueError("Page must have ordered integer sequence numbers")
            previous = seq
            if seq in rows and rows[seq] != row:
                raise ValueError("Conflicting rows for one sequence")
            if row.get("event_type") not in {"llm.human.input", "llm.ai.response", "llm.tool.result"}:
                raise ValueError("Use persisted message pages, not mixed event/SSE streams")
            if not isinstance(row.get("content"), dict):
                raise ValueError("Invalid message content")
            rows[seq] = row
            if len(rows) > MAX_ROWS:
                raise ValueError("Too many messages")
    if not _count(run.get("message_count")) or run["message_count"] != len(rows):
        complete = False
        findings.append("native_message_count_mismatch")
    if run["status"] not in {"success", "error", "timeout", "interrupted"}:
        complete = False
        findings.append("run_not_terminal")
    return [rows[key] for key in sorted(rows)], complete, findings


def reconcile_run(run: dict, pages: list[dict], *, case_id: str, variant: str, repeat_index: int, commit: str) -> ReconciledRecord:
    """Promote totals only after final-page completeness and native-bucket agreement."""
    base = project_run(run, case_id=case_id, variant=variant, repeat_index=repeat_index, commit=commit)
    rows, complete, findings = _pages(run, pages)
    calls: dict[str, dict] = {}
    requests: dict[str, str] = {}
    results: dict[str, dict] = {}
    duplicates = 0
    identity_missing = False
    for row in rows:
        content = row["content"]
        if row["event_type"] == "llm.ai.response":
            metadata = row.get("metadata")
            if not isinstance(metadata, dict):
                identity_missing = True
                continue
            call_id = metadata.get("langchain_run_id")
            if not isinstance(call_id, str) or not call_id.strip():
                identity_missing = True
                continue
            caller = metadata.get("caller")
            category = "lead_agent" if caller == "lead_agent" else "subagent" if isinstance(caller, str) and caller.startswith("subagent:") else "middleware" if isinstance(caller, str) and caller.startswith("middleware:") else "unknown"
            projection = {"category": category, "usage": metadata.get("usage"), "status": metadata.get("status"), "caller": caller, "model": metadata.get("model"), "tool_signature": _digest(content.get("tool_calls", []))}
            if call_id in calls:
                if calls[call_id] != projection:
                    raise ValueError("Conflicting final usage for one callback ID")
                duplicates += 1
            else:
                calls[call_id] = projection
            tools = content.get("tool_calls", [])
            if not isinstance(tools, list):
                raise ValueError("Invalid tool calls")
            row_tool_ids = set()
            for tool in tools:
                if not isinstance(tool, dict) or not isinstance(tool.get("id"), str) or not tool["id"]:
                    raise ValueError("Tool request has no identifier")
                if tool["id"] in row_tool_ids:
                    raise ValueError("Duplicate tool request ID in one response")
                row_tool_ids.add(tool["id"])
                if tool["id"] in requests and requests[tool["id"]] != call_id:
                    raise ValueError("Tool request ID reused across model calls")
                requests[tool["id"]] = call_id
        elif row["event_type"] == "llm.tool.result":
            tool_id = content.get("tool_call_id")
            if not isinstance(tool_id, str) or not tool_id:
                raise ValueError("Tool result has no request ID")
            projection = {"status": content.get("status"), "content_hash": _digest(content)}
            if tool_id in results and results[tool_id] != projection:
                raise ValueError("Conflicting tool results")
            results[tool_id] = projection
    if identity_missing:
        findings.append("missing_callback_identity")
    groups: dict[str, list[dict]] = {category: [] for category in CATEGORIES}
    for call in calls.values():
        if call["category"] not in groups:
            findings.append("unknown_caller")
        else:
            groups[call["category"]].append(call)
    buckets = {}
    valid_usage = not identity_missing and len(calls) > 0
    for category, items in groups.items():
        inputs, outputs, caches = [], [], []
        for call in items:
            usage = call["usage"]
            if not isinstance(usage, dict) or not all(_count(usage.get(key)) for key in ("input_tokens", "output_tokens", "total_tokens")) or usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"] or call["status"] != "ok":
                valid_usage = False
                continue
            inputs.append(usage["input_tokens"])
            outputs.append(usage["output_tokens"])
            details = usage.get("input_token_details")
            cache = details.get("cache_read") if isinstance(details, dict) else None
            if _count(cache) and cache <= usage["input_tokens"]:
                caches.append(cache)
        known = len(inputs) == len(items)
        if not known:
            findings.append("missing_or_invalid_usage")
        if len(caches) != len(items):
            findings.append("cache_usage_unknown")
        buckets[category] = Bucket(observed_calls=len(items), input_tokens=sum(inputs) if known else None, output_tokens=sum(outputs) if known else None, cached_tokens=sum(caches) if known and len(caches) == len(items) else None)
    if any(call["category"] == "unknown" for call in calls.values()):
        valid_usage = False
    native = base.reported_usage
    observed_input = sum(bucket.input_tokens or 0 for bucket in buckets.values())
    observed_output = sum(bucket.output_tokens or 0 for bucket in buckets.values())
    matched = valid_usage and complete and native.llm_call_count == len(calls) and native.total_input_tokens == observed_input and native.total_output_tokens == observed_output and native.total_tokens == observed_input + observed_output
    if valid_usage:
        for category in CATEGORIES:
            bucket = buckets[category]
            matched = matched and getattr(native, f"{category}_tokens") == bucket.input_tokens + bucket.output_tokens
    if not matched:
        findings.append("usage_not_reconciled")
    orphan = set(results) - set(requests)
    unresolved = set(requests) - set(results)
    tools_matched = complete and not identity_missing and not orphan and not unresolved and all(item["status"] in {"success", "error"} for item in results.values())
    if not tools_matched:
        findings.append("tools_not_reconciled")
    data = base.model_dump()
    data.update(
        schema_version=2,
        collection_scope="persisted_final_message_reconciliation",
        messages_payload_sha256=_digest(pages),
        usage_reconciled=bool(matched),
        tool_counts_reconciled=tools_matched,
        observed_calls=len(calls),
        duplicate_calls=duplicates,
        tool_requests=len(requests),
        tool_results=len(results),
        unmatched_tool_requests=len(unresolved),
        buckets=buckets,
        findings=sorted(set(findings)),
        input_tokens=observed_input if matched else None,
        output_tokens=observed_output if matched else None,
        cached_tokens=sum(bucket.cached_tokens for bucket in buckets.values()) if matched and all(bucket.cached_tokens is not None for bucket in buckets.values()) else None,
        tool_calls=len(results) if tools_matched else None,
        failed_tool_calls=sum(item["status"] == "error" for item in results.values()) if tools_matched else None,
    )
    return ReconciledRecord.model_validate(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--page", type=Path, action="append", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--repeat-index", type=int, default=0)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    if len(args.page) > 20:
        parser.error("At most twenty message pages are accepted")
    try:
        result = reconcile_run(read_json(args.run), [read_json(path) for path in args.page], case_id=args.case_id, variant=args.variant, repeat_index=args.repeat_index, commit=args.commit)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        print('{"status":"invalid_reconciliation_input"}')
        print("Unable to reconcile saved messages; verify pages, scope and identities.", file=sys.stderr)
        raise SystemExit(2) from None
    print(result.model_dump_json(indent=2))
    raise SystemExit(0 if result.usage_reconciled and result.tool_counts_reconciled else 1)


if __name__ == "__main__":
    main()
