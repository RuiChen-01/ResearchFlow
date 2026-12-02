"""Offline descriptive figures from archived smoke runs, without causal claims."""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from researchflow.evaluation.reporting import summarize_jobs

FIELDS = ("input_tokens", "output_tokens", "cached_tokens", "duration_ms", "tool_calls")


def validate_data(data: dict) -> None:
    """Validate bounded plot coordinates; missing measurements never become zero."""
    if data.get("schema_version") != 1 or data.get("kind") != "descriptive_frozen_smoke":
        raise ValueError("Unsupported figure data")
    rows = data.get("jobs")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 24:
        raise ValueError("One to twenty-four figure rows required")
    seen = set()
    for row in rows:
        if row["case_id"] not in {f"A{i:02}" for i in range(1, 7)} or row["variant"] not in {"B0", "B1"}:
            raise ValueError("Unknown smoke case/variant")
        if not isinstance(row["run_id"], str) or not row["run_id"].strip() or row["run_id"] in seen:
            raise ValueError("Duplicate/missing run")
        seen.add(row["run_id"])
        if type(row["batch_index"]) is not int or not 1 <= row["batch_index"] <= 8:
            raise ValueError("Invalid batch index")
        for field in FIELDS:
            value = row.get(field)
            if value is not None and (type(value) is not int or not 0 <= value <= 10**12):
                raise ValueError("Invalid figure coordinate")
        if row.get("cached_tokens") is not None and (row.get("input_tokens") is None or row["cached_tokens"] > row["input_tokens"]):
            raise ValueError("Cached input is not additional input")
    controls = data.get("controls")
    if not isinstance(controls, list) or len(controls) > 8:
        raise ValueError("Bounded separate controls required")


def series(data: dict) -> dict[str, list]:
    """Return exact coordinates with explicit None for incomplete token totals."""
    validate_data(data)
    rows = data["jobs"]
    return {
        "total_tokens": [row["input_tokens"] + row["output_tokens"] if row.get("input_tokens") is not None and row.get("output_tokens") is not None else None for row in rows],
        "duration_seconds": [row["duration_ms"] / 1000 if row.get("duration_ms") is not None else None for row in rows],
        "cached_tokens": [row.get("cached_tokens") for row in rows],
        "tool_calls": [row.get("tool_calls") for row in rows],
    }


def collect_data(batches: list[Path], controls: list[Path]) -> dict:
    """Reuse review identity/source checks, then bind original jobs and v2 metrics."""
    # Collection uses the backend environment; rendering imports only stdlib/matplotlib.
    from researchflow.evaluation.review import ROOT, build_packet, evidence_path, read_bound

    if len(controls) > 8:
        raise ValueError("Too many controls")
    packet = build_packet(batches)
    rows, provenance = [], {}
    batch_indices = {}
    for job in packet["jobs"]:
        batch_indices.setdefault(job["batch"], len(batch_indices) + 1)
        folder = ROOT / job["artifact_directory"]
        raw, job_sha = read_bound(evidence_path(folder / "job.json"))
        metrics, metrics_sha = read_bound(evidence_path(folder / "metrics.json"))
        if job_sha != job["job_sha256"] or any(metrics.get(key) != job[key] for key in ("run_id", "case_id", "variant")) or metrics.get("status") != raw.get("native_status"):
            raise ValueError("Job/metric identity or status mismatch")
        if any(metrics.get(key) != raw.get(key) for key in FIELDS) or metrics.get("usage_reconciled") != raw.get("usage_reconciled"):
            raise ValueError("Summary metrics disagree with v2 record")
        for name, digest in [("job.json", job_sha), ("metrics.json", metrics_sha)]:
            provenance[(folder / name).relative_to(ROOT).as_posix()] = digest
        provenance[job["batch"] + "/summary.json"] = job["summary_sha256"]
        rows.append({**raw, "batch_index": batch_indices[job["batch"]], "batch": job["batch"], "model_name": metrics.get("model_name"), "commit": metrics.get("commit")})
    separate_controls, seen = [], {row["run_id"] for row in rows}
    for path in controls:
        path = evidence_path(path)
        observed, digest = read_bound(path)
        run_id = observed.get("run_id")
        if not isinstance(run_id, str) or not run_id or run_id in seen or not observed.get("purpose"):
            raise ValueError("Explicit distinct control identity/purpose required")
        seen.add(run_id)
        provenance[path.relative_to(ROOT).as_posix()] = digest
        separate_controls.append(
            {
                "run_id": run_id,
                "purpose": observed["purpose"],
                "native_status": (observed.get("final_run") or {}).get("status"),
                "duration_ms": observed.get("duration_ms"),
                "client_timed_out": observed.get("client_timed_out"),
                "cancellation_confirmed": observed.get("cancellation_confirmed"),
                "input_tokens": None,
                "output_tokens": None,
                "note": "Control observation alone cannot establish normalized usage or vendor requests.",
            }
        )
    data = {
        "schema_version": 1,
        "kind": "descriptive_frozen_smoke",
        "dataset_sha256": packet["dataset_sha256"],
        "jobs": sorted(rows, key=lambda row: (row["case_id"], row["variant"], row["batch_index"])),
        "controls": separate_controls,
        "batches": batch_indices,
        "source_file_sha256": provenance,
        "summary": summarize_jobs(rows),
        "all_submissions_status_counts": summarize_jobs(rows + separate_controls)["native_status_counts"],
        "human_quality": None,
        "estimated_cost": None,
        "agent_recovery_verified": False,
    }
    validate_data(data)
    return data


def descriptive_stats(data: dict) -> list[dict]:
    """Report denominators per batch/variant, without pooling batches or P95."""
    validate_data(data)
    groups = sorted({(row["batch_index"], row["variant"]) for row in data["jobs"]})
    results = []
    for batch, variant in groups:
        rows = [row for row in data["jobs"] if (row["batch_index"], row["variant"]) == (batch, variant)]
        values = series({**data, "jobs": rows})
        for metric, entries in values.items():
            known = [value for value in entries if value is not None]
            results.append(
                {
                    "batch_index": batch,
                    "variant": variant,
                    "metric": metric,
                    "attempts": len(rows),
                    "known": len(known),
                    "missing": len(rows) - len(known),
                    "mean": statistics.mean(known) if known else None,
                    "median": statistics.median(known) if known else None,
                }
            )
    return results


def write_data(data: dict, output: Path) -> None:
    """Create exclusive chart data, per-run CSV and separate control summary."""
    validate_data(data)
    stats = descriptive_stats(data)
    output.mkdir(exist_ok=False)
    for name, value in [("chart-data.json", data), ("descriptive-stats.json", stats)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["batch_index", "batch", "case_id", "variant", "run_id", "native_status", "client_timed_out", *FIELDS, "usage_reconciled"]
    with (output / "runs.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in data["jobs"])
    lines = [
        "# 描述性运行汇总",
        "",
        f"当前归档数据含{len(data['batches'])}批、{len(data['jobs'])}次任务尝试；分组分母见descriptive-stats.json，逐题样本数见图注。批次/缓存/顺序未控制，不计算收益百分比、P95或质量通过率。",
        "",
        f"任务状态：{json.dumps(data['summary']['native_status_counts'])}；人工质量与价格未纳入。",
        "",
        "取消/故障控制独立列出，不能隐藏或并入正常题目质量分母：",
        "",
    ]
    lines.extend(json.dumps(control, ensure_ascii=False) for control in data["controls"])
    lines += ["", "全部已知提交状态（含控制）：" + json.dumps(data["all_submissions_status_counts"]), "", "图数据中的batch_index对应：", ""]
    lines.extend(f"- {index}: {batch}" for batch, index in data["batches"].items())
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render(data: dict, output: Path) -> None:
    """Plot exact per-run bars and mark missing values, with contextual captions."""
    values = series(data)
    if output.exists():
        raise FileExistsError("Existing figure directory")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "font.family": ["DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.1,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "researchflow-smoke-v1",
    }
    rows = data["jobs"]
    labels = [f"{row['case_id']} {row['variant']} [batch {row['batch_index']}]" + ("" if row.get("native_status") == "success" else " *") for row in rows]
    with plt.rc_context(styles):
        fig, axes = plt.subplots(2, 2, figsize=(16, max(11, len(rows) * 0.80)))
        fig.subplots_adjust(left=0.13, right=0.98, top=0.84, bottom=0.25, wspace=0.55, hspace=0.46)
        panels = [
            ("total_tokens", "A  Input + output tokens", "Tokens (cached input already included)"),
            ("duration_seconds", "B  Observed task latency", "Seconds: submit to confirmed terminal"),
            ("cached_tokens", "C  Cached input tokens", "Tokens (subset of input; not added again)"),
            ("tool_calls", "D  Tool calls", "Calls (file reads / discovery included)"),
        ]
        for axis, (metric, title, xlabel) in zip(axes.flat, panels, strict=True):
            known = [value for value in values[metric] if value is not None]
            maximum = max(known, default=0) or 1
            for i, (row, value) in enumerate(zip(rows, values[metric], strict=True)):
                if value is None:
                    axis.text(maximum * 0.02, i, "NA", va="center", color="#767676")
                    continue
                axis.barh(i, value, height=0.65, color="#3775BA" if row["variant"] == "B0" else "#42949E", edgecolor="#272727", linewidth=0.6, hatch="" if row["variant"] == "B0" else "//")
                label = f"{value:,.3f}" if metric == "duration_seconds" else f"{value:,}"
                axis.text(value + maximum * 0.02, i, label, va="center", fontsize=9)
            axis.set(yticks=range(len(rows)), yticklabels=labels, xlim=(0, maximum * 1.25), title=title, xlabel=xlabel)
            axis.invert_yaxis()
            axis.grid(axis="x", alpha=0.15)
            axis.set_axisbelow(True)
            for i in range(2, len(rows), 2):
                axis.axhline(i - 0.5, color="#CFCECE", linewidth=0.5)
        models = sorted({str(row.get("model_name") or "unknown") for row in rows})
        fig.suptitle(f"ResearchFlow | descriptive archived smoke runs (N={len(rows)})\nModel: {', '.join(models)} | B0: baseline; B1: research Skill", fontsize=16, fontweight="bold")
        status_counts = summarize_jobs(rows)["native_status_counts"]
        cell_counts = {}
        for row in rows:
            key = (row["batch_index"], row["case_id"], row["variant"])
            cell_counts[key] = cell_counts.get(key, 0) + 1
        n_values = sorted(set(cell_counts.values()))
        footer = [
            f"Per batch/case/variant n={','.join(map(str, n_values))}; {len({row['batch_index'] for row in rows})} batches. Order/cache not controlled; no causal benefit claim.",
            f"Task statuses: {json.dumps(status_counts, sort_keys=True)}. Missing values: NA; genuine zero: 0. * = non-success/unknown status.",
            "Frozen metadata tasks; A06 explains simulated provider traces and does not verify Agent recovery.",
            f"Separate controls: {len(data['controls'])}; statuses: {json.dumps(summarize_jobs(data['controls'])['native_status_counts'], sort_keys=True)}; usage not inferred from native defaults.",
            "Human quality not included; price unknown. No quality pass rate, P95 or savings percentage. Sources: chart-data.json / runs.csv.",
        ]
        caption = fig.text(0.02, 0.035, "\n".join(footer), fontsize=10, linespacing=1.5)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        title_box = fig._suptitle.get_window_extent(renderer)
        caption_box = caption.get_window_extent(renderer)
        boxes = [axis.get_tightbbox(renderer) for axis in axes.flat]
        if any(box.overlaps(title_box) or box.overlaps(caption_box) for box in boxes) or any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[i + 1 :]):
            plt.close(fig)
            raise ValueError("Figure text/panels overlap")
        if any(box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height for box in [*boxes, title_box, caption_box]):
            plt.close(fig)
            raise ValueError("Figure text outside canvas")
        output.mkdir(exist_ok=False)
        for suffix in ("png", "svg"):
            fig.savefig(output / f"smoke-runs.{suffix}", dpi=300, facecolor="white", metadata={"Date": None} if suffix == "svg" else None)
        fig.savefig(output / "smoke-preview.png", dpi=120, facecolor="white")
        plt.close(fig)
    (output / "render-environment.json").write_text(
        json.dumps(
            {"python": sys.version.split()[0], "matplotlib": matplotlib.__version__, "layout_bounds_checked": True, "data_payload_sha256": hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    collect = subparsers.add_parser("collect")
    collect.add_argument("--batch", type=Path, action="append", required=True)
    collect.add_argument("--control", type=Path, action="append", default=[])
    collect.add_argument("--output", type=Path, required=True)
    plot = subparsers.add_parser("render")
    plot.add_argument("--data", type=Path, required=True)
    plot.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "collect":
            data = collect_data(args.batch, args.control)
            write_data(data, args.output)
        else:
            # Rendering needs only the dedicated exported JSON, not the backend SDK.
            if args.data.suffix.lower() != ".json" or args.data.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("Bounded figure JSON required")
            data = json.loads(args.data.read_text(encoding="utf-8"))
            render(data, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
        print("Figure input/render failed; no input contents displayed.", file=sys.stderr)
        return 2
    print(json.dumps({"jobs": len(data["jobs"]), "controls": len(data["controls"]), "quality": None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
