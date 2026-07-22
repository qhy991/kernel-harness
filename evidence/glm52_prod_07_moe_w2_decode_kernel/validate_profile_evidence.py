#!/usr/bin/env python3
"""Fail-closed audit for one selected production-W2 profiling attempt."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[1]
TARGET_KERNEL = "sm100_fp8_fp4_gemm_1d1d"
ALIGNMENTS = (16, 32, 64, 96, 128)
BUCKETS = {
    "m16": "moe_w2_grouped_decode_m16",
    "m32": "moe_w2_grouped_decode_m32",
    "m16_current_source_m5": "moe_w2_grouped_decode_m16_current_source_m5",
    "m32_current_source_m9": "moe_w2_grouped_decode_m32_current_source_m9",
}
KINDS = {
    "nsys": ("nsys", ".nsys-rep", "nsys_metadata", "nsys_cuda_gpu_kern_sum"),
    "ncu_full": ("full", ".ncu-rep", "ncu_full_metadata", "ncu_full_details"),
    "ncu_source": ("source", ".ncu-rep", "ncu_source_metadata", "ncu_source_details"),
}

if str(EVIDENCE) not in sys.path:
    sys.path.insert(0, str(EVIDENCE))
import summarize_paired as campaign  # noqa: E402


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_directory(path: Path, expected_parent: Path) -> Path:
    expect(path.parent.resolve() == expected_parent.resolve(), f"unsafe directory path: {path}")
    expect(path.is_dir() and not path.is_symlink(), f"missing or linked directory: {path}")
    expect(path.resolve() == path, f"non-canonical directory path: {path}")
    return path


def require_artifact(path: Path, expected_parent: Path) -> Path:
    expect(path.parent.resolve() == expected_parent.resolve(), f"artifact escaped attempt: {path}")
    expect(path.is_file() and not path.is_symlink(), f"missing or linked artifact: {path}")
    expect(path.stat().st_size > 0, f"empty artifact: {path}")
    expect(path.resolve() == path, f"non-canonical artifact path: {path}")
    return path


def atomic_write_new_or_check(path: Path, text: str) -> None:
    if path.exists():
        expect(path.is_file() and not path.is_symlink(), f"unsafe existing summary: {path}")
        expect(path.read_text() == text, f"existing validated summary drifted: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_ncu_report() -> Any:
    candidates = [
        Path("/opt/nvidia/nsight-compute/2026.1.1/extras/python"),
        Path("/opt/nvidia/nsight-compute/2025.3.1/extras/python"),
        Path("/opt/nvidia/nsight-compute/2025.1.1/extras/python"),
    ]
    for candidate in candidates:
        if (candidate / "ncu_report.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            break
    try:
        return importlib.import_module("ncu_report")
    except Exception as exc:  # pragma: no cover - host installation failure
        raise RuntimeError("Nsight Compute Python bindings are required for strict audit") from exc


def one_target_action(ncu_report: Any, report_path: Path) -> Any:
    report = ncu_report.load_report(report_path)
    actions = []
    total_actions = 0
    for range_index in range(report.num_ranges()):
        report_range = report.range_by_idx(range_index)
        for action_index in range(report_range.num_actions()):
            action = report_range.action_by_idx(action_index)
            total_actions += 1
            if TARGET_KERNEL in action.name():
                actions.append(action)
    expect(len(actions) == 1, f"{report_path}: expected exactly one target action; got {len(actions)}")
    return actions[0], total_actions


def audit_full_report(ncu_report: Any, report_path: Path) -> dict[str, Any]:
    action, total_actions = one_target_action(ncu_report, report_path)
    names = set(action.metric_names())
    families = {
        "timing": [name for name in names if name.startswith("gpu__time_duration")],
        "launch": [name for name in names if name.startswith("launch__")],
        "compute": [name for name in names if name.startswith(("sm__", "gpu__compute"))],
        "memory": [name for name in names if name.startswith(("dram__", "l1tex__", "lts__"))],
        "scheduler": [name for name in names if name.startswith("smsp__")],
        "pm_sampling": [name for name in names if name.startswith("pmsampling:")],
        "tensor": [name for name in names if "tensor" in name],
        "eligible_warps": [name for name in names if "warps_eligible" in name],
        "local_memory": [name for name in names if "op_local" in name],
        "global_store": [name for name in names if "global_st" in name],
    }
    missing = sorted(key for key, values in families.items() if not values)
    expect(not missing, f"{report_path}: missing full-profile metric families: {missing}")
    expect("launch__registers_per_thread" in names, f"{report_path}: register metric missing")
    expect(any("waves_per_multiprocessor" in name for name in names), f"{report_path}: CTA-wave metric missing")
    return {
        "kernel": action.name(),
        "total_actions": total_actions,
        "target_actions": 1,
        "metric_count": len(names),
        "metric_family_counts": {key: len(values) for key, values in sorted(families.items())},
    }


def audit_source_report(ncu_report: Any, report_path: Path) -> dict[str, Any]:
    action, total_actions = one_target_action(ncu_report, report_path)
    names = set(action.metric_names())
    source_names = sorted(name for name in names if name.startswith("smsp__pcsamp_"))
    stall_names = [name for name in source_names if "warps_issue_stalled" in name]
    expect("smsp__pcsamp_sample_count" in names, f"{report_path}: SourceCounters sample count missing")
    expect(stall_names, f"{report_path}: SourceCounters stall metrics missing")
    correlated_instances = 0
    correlated_lines: set[tuple[str, int]] = set()
    for name in stall_names:
        metric = action.metric_by_name(name)
        if metric is None or metric.num_instances() == 0 or not metric.has_correlation_ids():
            continue
        correlation_ids = metric.correlation_ids()
        for index in range(metric.num_instances()):
            source = action.source_info(correlation_ids.as_uint64(index))
            if source is not None and source.file_name() and int(source.line()) > 0:
                correlated_instances += 1
                correlated_lines.add((source.file_name(), int(source.line())))
    expect(correlated_instances > 0, f"{report_path}: no SourceCounters PC mapped to a source line")
    return {
        "kernel": action.name(),
        "total_actions": total_actions,
        "target_actions": 1,
        "metric_count": len(names),
        "source_counter_metrics": len(source_names),
        "correlated_instances": correlated_instances,
        "correlated_source_lines": len(correlated_lines),
    }


def audit_nsys_extract(path: Path) -> dict[str, Any]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    name_field = next((field for field in fields if field.strip().casefold() in {"name", "kernel name"}), None)
    instances_field = next((field for field in fields if field.strip().casefold() == "instances"), None)
    expect(name_field is not None and instances_field is not None, f"{path}: malformed Nsys kernel summary")
    targets = [row for row in rows if TARGET_KERNEL in row.get(name_field, "")]
    expect(len(targets) == 1, f"{path}: expected one aggregated target row; got {len(targets)}")
    raw_instances = targets[0][instances_field].replace(",", "").strip()
    occurrences = int(float(raw_instances))
    expect(occurrences == 1, f"{path}: expected one target occurrence; got {occurrences}")
    return {"target_rows": 1, "target_occurrences": occurrences}


def config_signature(log_path: Path) -> str:
    signatures = set()
    for line in log_path.read_text(errors="replace").splitlines():
        marker = "): GemmConfig("
        if "GemmDesc(gemm_type=2" in line and marker in line:
            signatures.add("GemmConfig(" + line.split(marker, 1)[1].strip())
    expect(len(signatures) == 1, f"{log_path}: expected one unique masked-GEMM config; got {len(signatures)}")
    return next(iter(signatures))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--alignment", type=int, choices=ALIGNMENTS, required=True)
    parser.add_argument("--attempt", required=True, help="generated profile attempt basename")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve(strict=True)
    expect(manifest_path.is_file() and not args.manifest.is_symlink(), f"unsafe manifest: {args.manifest}")
    manifest = campaign._init_or_load_manifest(
        manifest_path, create=False, require_measurement_head=False
    )
    campaign_id = manifest["campaign_id"]
    attempt_pattern = re.compile(
        rf"profile_{re.escape(campaign_id)}_\d{{8}}T\d{{6}}Z_\d+_\d+"
    )
    expect(Path(args.attempt).name == args.attempt, "--attempt must be a basename, not a path")
    expect(attempt_pattern.fullmatch(args.attempt) is not None, "attempt name/campaign mismatch")

    run_name = "moe-w2-packed-baseline" if args.alignment == 128 else f"moe-w2-alignment{args.alignment}"
    profile_root = (ROOT / "profile").resolve()
    run_dir = require_directory(profile_root / run_name, profile_root)
    report_root = require_directory(run_dir / "reports", run_dir)
    profile_analysis_root = require_directory(run_dir / "analysis" / "profiles", run_dir / "analysis")
    report_dir = require_directory(report_root / args.attempt, report_root)
    attempt_dir = require_directory(profile_analysis_root / args.attempt, profile_analysis_root)
    cache_dir = require_directory(run_dir / "cache", run_dir)

    expected_reports = {
        f"{stem}_{bucket}{suffix}"
        for bucket in BUCKETS
        for stem, suffix, _, _ in KINDS.values()
    }
    expected_logs = {
        f"{stem}_{bucket}.log"
        for bucket in BUCKETS
        for stem, _, _, _ in KINDS.values()
    }
    expected_metadata = {
        f"{metadata_stem}_{bucket}.json"
        for bucket in BUCKETS
        for _, _, metadata_stem, _ in KINDS.values()
    }
    expected_extracts = {
        f"{extract_stem}_{bucket}.csv"
        for bucket in BUCKETS
        for _, _, _, extract_stem in KINDS.values()
    }
    observed_reports = {
        path.name
        for path in report_dir.iterdir()
        if path.name.endswith((".ncu-rep", ".nsys-rep"))
    }
    observed_logs = {path.name for path in report_dir.glob("*.log")}
    observed_metadata = {path.name for path in attempt_dir.glob("*_metadata_*.json")}
    observed_extracts = {path.name for path in attempt_dir.glob("*.csv")}
    expect(observed_reports == expected_reports, "profile report set is incomplete or contaminated")
    expect(observed_logs == expected_logs, "profile log set is incomplete or contaminated")
    expect(observed_metadata == expected_metadata, "config metadata set is incomplete or contaminated")
    expect(observed_extracts == expected_extracts, "profile extract set is incomplete or contaminated")

    ncu_report = load_ncu_report()
    artifact_hashes: dict[str, str] = {str(manifest_path): sha256(manifest_path)}
    report_audits: dict[str, Any] = {}
    gpu_uuids: set[str] = set()
    gpu_names: set[str] = set()
    stock_sms: set[int] = set()
    config_signatures: set[str] = set()
    required_count = 0

    for bucket, workload in BUCKETS.items():
        report_audits[workload] = {}
        for kind, (stem, suffix, metadata_stem, extract_stem) in KINDS.items():
            report = require_artifact(report_dir / f"{stem}_{bucket}{suffix}", report_dir)
            log = require_artifact(report_dir / f"{stem}_{bucket}.log", report_dir)
            metadata = require_artifact(attempt_dir / f"{metadata_stem}_{bucket}.json", attempt_dir)
            extract = require_artifact(attempt_dir / f"{extract_stem}_{bucket}.csv", attempt_dir)
            data = campaign.validate_config_metadata(
                metadata,
                manifest,
                workload=workload,
                alignment=args.alignment,
                num_sms=None,
            )
            expect(Path(data["config_log_path"]).resolve() == log, f"{metadata}: wrong exact config log")
            gpu_uuids.add(data["active_gpu"]["uuid"])
            gpu_names.add(data["active_gpu"]["name"])
            stock_sms.add(int(data["stock_num_sms"]))
            config_signatures.add(config_signature(log))

            if kind == "nsys":
                audit = audit_nsys_extract(extract)
            elif kind == "ncu_full":
                audit = audit_full_report(ncu_report, report)
                expect(TARGET_KERNEL in extract.read_text(errors="replace"), f"{extract}: target absent")
            else:
                audit = audit_source_report(ncu_report, report)
                expect(TARGET_KERNEL in extract.read_text(errors="replace"), f"{extract}: target absent")
            report_audits[workload][kind] = audit
            for artifact in (report, log, metadata, extract):
                artifact_hashes[str(artifact.relative_to(ROOT))] = sha256(artifact)
            required_count += 1

    expect(required_count == 12, f"internal artifact matrix error: {required_count}")
    expect(len(gpu_uuids) == len(gpu_names) == len(stock_sms) == 1, "mixed GPU/SM provenance")
    expect(all("B200" in name for name in gpu_names), f"profile was not collected on B200: {gpu_names}")
    expect(stock_sms == {148}, f"unexpected stock SM count: {stock_sms}")
    expect(len(config_signatures) == 1, "selected DeepGEMM config differs within attempt")

    cache_hashes = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in sorted(cache_dir.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }
    expect(cache_hashes, f"empty JIT cache: {cache_dir}")
    payload = {
        "schema_version": 1,
        "validation": "PASS",
        "campaign_id": campaign_id,
        "selection": {
            "alignment": args.alignment,
            "role": "stock" if args.alignment == 128 else "candidate",
            "attempt": args.attempt,
            "run": str(run_dir.relative_to(ROOT)),
        },
        "provenance": {
            "kernel_harness_head": manifest["git_heads"]["kernel_harness"],
            "sglang_head": manifest["git_heads"]["sglang"],
            "gpu_uuid": next(iter(gpu_uuids)),
            "gpu_name": next(iter(gpu_names)),
            "stock_num_sms": next(iter(stock_sms)),
            "jit_cache": str(cache_dir.relative_to(ROOT)),
            "selected_config_sha256": hashlib.sha256(next(iter(config_signatures)).encode()).hexdigest(),
            "ncu_python_module": str(Path(ncu_report.__file__).resolve()),
        },
        "artifact_counts": {
            "reports": 12,
            "config_metadata": 12,
            "logs": 12,
            "extracts": 12,
            "jit_cache_files": len(cache_hashes),
        },
        "reports": report_audits,
        "artifact_sha256": dict(sorted(artifact_hashes.items())),
        "jit_cache_sha256": dict(sorted(cache_hashes.items())),
    }
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    summary_path = attempt_dir / "validated_summary.json"
    atomic_write_new_or_check(summary_path, rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
