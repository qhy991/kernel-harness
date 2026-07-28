#!/usr/bin/env python3
"""Audit a task-27 default-off control artifact."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

from default_off_control import (
    BASE_COMMIT,
    FORWARD_PATH,
    FP8_PATH,
    FP8_UTILS_PATH,
    V2_COMMIT,
    _class_method,
    _function,
    _has_marker_getattr,
    _self_o_proj_calls,
    audit_result,
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _same_float(left: object, right: object) -> bool:
    try:
        return math.isclose(
            float(left),
            float(right),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    except (TypeError, ValueError):
        return False


def _paired_metric(
    series: dict,
    *,
    value_key: str,
    ratio: bool,
) -> tuple[list[float], list[str]]:
    errors: list[str] = []
    repeat = series.get("repeat")
    raw = series.get("raw_ordered_samples")
    if not isinstance(repeat, int) or repeat <= 0 or not isinstance(raw, list):
        return [], ["invalid repeat or raw samples"]
    pairs: list[dict[str, float]] = [{} for _ in range(repeat)]
    start_order = series.get("start_order")
    for sequence, sample in enumerate(raw):
        if not isinstance(sample, dict):
            errors.append(f"raw sample {sequence} is not an object")
            continue
        pair_index = sample.get("pair_index")
        position = sample.get("position")
        implementation = sample.get("implementation")
        if (
            not isinstance(pair_index, int)
            or pair_index < 0
            or pair_index >= repeat
            or position not in (0, 1)
            or implementation not in ("head", "patched_default_off")
        ):
            errors.append(f"raw sample {sequence} metadata mismatch")
            continue
        expected_order = start_order if pair_index % 2 == 0 else (
            "BA" if start_order == "AB" else "AB"
        )
        expected_names = (
            ("head", "patched_default_off")
            if expected_order == "AB"
            else ("patched_default_off", "head")
        )
        if (
            sample.get("sequence") != sequence
            or sample.get("order") != expected_order
            or implementation != expected_names[position]
        ):
            errors.append(f"raw sample {sequence} order mismatch")
        try:
            value = float(sample[value_key])
        except (KeyError, TypeError, ValueError):
            errors.append(f"raw sample {sequence} value mismatch")
            continue
        if not math.isfinite(value) or value <= 0:
            errors.append(f"raw sample {sequence} value is not positive finite")
        if implementation in pairs[pair_index]:
            errors.append(f"raw sample {sequence} duplicates {implementation}")
        pairs[pair_index][implementation] = value
    metrics: list[float] = []
    for pair_index, pair in enumerate(pairs):
        if set(pair) != {"head", "patched_default_off"}:
            errors.append(f"pair {pair_index} is incomplete")
            continue
        if ratio:
            metrics.append(pair["head"] / pair["patched_default_off"])
        else:
            metrics.append(pair["patched_default_off"] - pair["head"])
    return metrics, errors


def _source_errors(
    sources: dict,
    *,
    sglang_root: Path,
    sglang_head: str,
    kh_root: Path,
    kh_head: str,
) -> list[str]:
    errors: list[str] = []
    base_sources: dict[str, str] = {}
    patched_sources: dict[str, str] = {}
    for key, path in (
        ("forward_mla", FORWARD_PATH),
        ("fp8", FP8_PATH),
        ("fp8_utils", FP8_UTILS_PATH),
    ):
        record = sources.get(key, {})
        base = _git(sglang_root, "show", f"{BASE_COMMIT}:{path}")
        if base.returncode:
            errors.append(f"cannot read base source {path}")
        else:
            # The measurement harness deliberately used its `_git_show` helper,
            # whose output contract strips the terminal newline.
            base_sources[key] = base.stdout.strip()
            if _sha256_bytes(base_sources[key].encode()) != record.get(
                "base_sha256"
            ):
                errors.append(f"base source hash mismatch: {path}")
        patched = _git(sglang_root, "show", f"{sglang_head}:{path}")
        if patched.returncode:
            errors.append(f"cannot read recorded patched source {path}")
        else:
            patched_sources[key] = patched.stdout
            if _sha256_bytes(patched.stdout.encode()) != record.get(
                "patched_sha256"
            ):
                errors.append(f"patched source hash mismatch: {path}")

    harness = sources.get("control_harness", {})
    try:
        harness_relative = Path(harness.get("path", "")).resolve().relative_to(
            kh_root.resolve()
        )
    except (OSError, ValueError):
        errors.append("control harness path is outside kernel-harness repository")
    else:
        harness_blob = _git(kh_root, "show", f"{kh_head}:{harness_relative}")
        if harness_blob.returncode:
            errors.append("control harness source missing from recorded commit")
        elif _sha256_bytes(harness_blob.stdout.encode()) != harness.get("sha256"):
            errors.append("control harness source hash mismatch")

    if set(base_sources) != {"forward_mla", "fp8", "fp8_utils"} or set(
        patched_sources
    ) != {"forward_mla", "fp8", "fp8_utils"}:
        return errors
    try:
        base_forward = _class_method(
            base_sources["forward_mla"],
            "DeepseekMLAForwardMixin",
            "forward_absorb_core",
        )
        patched_forward = _class_method(
            patched_sources["forward_mla"],
            "DeepseekMLAForwardMixin",
            "forward_absorb_core",
        )
        base_apply = _class_method(
            base_sources["fp8"], "Fp8LinearMethod", "apply"
        )
        patched_apply = _class_method(
            patched_sources["fp8"], "Fp8LinearMethod", "apply"
        )
        base_stock = _function(
            base_sources["fp8_utils"],
            "deepgemm_w8a8_block_fp8_linear_with_fallback",
        )
        patched_stock = _function(
            patched_sources["fp8_utils"],
            "deepgemm_w8a8_block_fp8_linear_with_fallback",
        )
    except (AssertionError, SyntaxError) as error:
        errors.append(f"source AST audit failed: {error}")
        return errors
    if (
        _self_o_proj_calls(base_forward) != 1
        or _self_o_proj_calls(patched_forward) != 2
        or _has_marker_getattr(base_forward)
        or not _has_marker_getattr(patched_forward)
    ):
        errors.append("forward MLA source contract mismatch")
    if ast.dump(base_apply, include_attributes=False) != ast.dump(
        patched_apply, include_attributes=False
    ):
        errors.append("stock Fp8LinearMethod.apply AST differs")
    if ast.dump(base_stock, include_attributes=False) != ast.dump(
        patched_stock, include_attributes=False
    ):
        errors.append("stock DeepGEMM fallback AST differs")
    return errors


def _extra_errors(document: dict, *, verify_files: bool) -> list[str]:
    errors: list[str] = []
    sources = document.get("sources", {})
    repositories = document.get("repositories", {})
    sglang_record = repositories.get("sglang", {})
    kh_record = repositories.get("kernel_harness", {})
    sglang_root = Path(sglang_record.get("path", ""))
    kh_root = Path(kh_record.get("path", ""))
    sglang_head = str(sglang_record.get("head", ""))
    kh_head = str(kh_record.get("head", ""))

    for root, record, name in (
        (sglang_root, sglang_record, "sglang"),
        (kh_root, kh_record, "kernel_harness"),
    ):
        head = str(record.get("head", ""))
        if not root.is_dir():
            errors.append(f"{name} repository path missing")
            continue
        if _git(root, "cat-file", "-e", f"{head}^{{commit}}").returncode:
            errors.append(f"{name} recorded commit missing")
        if record.get("status") != []:
            errors.append(f"{name} was dirty during measurement")

    if (
        kh_root.is_dir()
        and kh_head
        and _git(
            kh_root,
            "merge-base",
            "--is-ancestor",
            V2_COMMIT,
            kh_head,
        ).returncode
    ):
        errors.append("exact task00 commit is not an ancestor")
    if sources.get("patched_commit") != sglang_head:
        errors.append("patched source commit does not match recorded SGLang head")

    if verify_files and sglang_root.is_dir() and kh_root.is_dir():
        errors.extend(
            _source_errors(
                sources,
                sglang_root=sglang_root,
                sglang_head=sglang_head,
                kh_root=kh_root,
                kh_head=kh_head,
            )
        )

    if document.get("mode") == "cpu":
        for name, control in document.get("controls", {}).items():
            medians: list[float] = []
            for index, series in enumerate(control.get("series", [])):
                deltas, pair_errors = _paired_metric(
                    series,
                    value_key="ns_per_call",
                    ratio=False,
                )
                errors.extend(
                    f"{name} series {index}: {item}" for item in pair_errors
                )
                if deltas:
                    median_delta = statistics.median(deltas)
                    medians.append(median_delta)
                    if not _same_float(
                        median_delta, series.get("median_delta_ns")
                    ):
                        errors.append(f"{name} series {index} median mismatch")
                    if len(series.get("paired_delta_ns", [])) != len(deltas) or any(
                        not _same_float(actual, expected)
                        for actual, expected in zip(
                            series.get("paired_delta_ns", []),
                            deltas,
                            strict=False,
                        )
                    ):
                        errors.append(f"{name} series {index} paired deltas mismatch")
            positive = max((max(0.0, item) for item in medians), default=math.inf)
            if not _same_float(
                positive,
                control.get("max_positive_series_median_delta_ns"),
            ):
                errors.append(f"{name} delta summary mismatch")
            try:
                budget = float(control.get("absolute_budget_ns"))
            except (TypeError, ValueError):
                budget = -math.inf
            if positive > budget:
                errors.append(f"{name} exceeds absolute budget")

    if document.get("mode") == "gpu":
        cpu = document.get("cpu_control", {})
        cpu_path = Path(cpu.get("path", ""))
        if verify_files and cpu_path.is_file():
            cpu_document = json.loads(cpu_path.read_text())
            cpu_report = audit_result(cpu_document, verify_files=True)
            errors.extend(f"CPU control: {item}" for item in cpu_report["errors"])
            errors.extend(
                f"CPU control: {item}"
                for item in _extra_errors(cpu_document, verify_files=True)
            )
        for name, bucket in document.get("buckets", {}).items():
            try:
                minimum = float(bucket.get("minimum_series_speedup"))
            except (TypeError, ValueError):
                minimum = math.inf
                errors.append(f"{name} minimum speedup is invalid")
            recomputed_series_pass = True
            for index, series in enumerate(bucket.get("series", [])):
                speedups, pair_errors = _paired_metric(
                    series,
                    value_key="latency_ms_per_call",
                    ratio=True,
                )
                errors.extend(
                    f"{name} series {index}: {item}" for item in pair_errors
                )
                if speedups:
                    median_speedup = statistics.median(speedups)
                    if not _same_float(
                        median_speedup, series.get("median_speedup")
                    ):
                        errors.append(f"{name} series {index} median mismatch")
                    if len(series.get("paired_speedups", [])) != len(
                        speedups
                    ) or any(
                        not _same_float(actual, expected)
                        for actual, expected in zip(
                            series.get("paired_speedups", []),
                            speedups,
                            strict=False,
                        )
                    ):
                        errors.append(
                            f"{name} series {index} paired speedups mismatch"
                        )
                    recomputed_series_pass &= median_speedup >= minimum
                else:
                    recomputed_series_pass = False
            if (
                bucket.get("all_series_non_regressing")
                is not recomputed_series_pass
            ):
                errors.append(f"{name} series pass summary mismatch")
            profiler = bucket.get("profiler", {})
            head_profile = profiler.get("head", {})
            patched_profile = profiler.get("patched_default_off", {})
            recomputed_profile_equal = (
                len(head_profile.get("events", []))
                == len(patched_profile.get("events", []))
                and head_profile.get("kernel_identities")
                == patched_profile.get("kernel_identities")
            )
            if profiler.get("equal") is not recomputed_profile_equal:
                errors.append(f"{name} profiler equality summary mismatch")
            graphs = bucket.get("graphs", {})
            head_graph = graphs.get("head", {})
            patched_graph = graphs.get("patched_default_off", {})
            recomputed_graph_equal = (
                head_graph.get("node_count") == patched_graph.get("node_count")
                and head_graph.get("node_type_counts")
                == patched_graph.get("node_type_counts")
                and head_graph.get("kernel_identities")
                == patched_graph.get("kernel_identities")
                and head_graph.get("forbidden_nodes") == []
                and patched_graph.get("forbidden_nodes") == []
                and head_graph.get("non_default_stream") is True
                and patched_graph.get("non_default_stream") is True
            )
            if graphs.get("equal") is not recomputed_graph_equal:
                errors.append(f"{name} graph equality summary mismatch")
            observations = bucket.get("jit_observations", [])
            recomputed_clean = bool(observations) and all(
                item.get("clean") is True
                and item.get("new_imports") == []
                and item.get("new_shared_objects") == []
                and item.get("cache_changes") == []
                and item.get("candidate_artifact_changes") == []
                for item in observations
            )
            if (
                bucket.get("no_jit_or_import_activity_during_timing")
                is not recomputed_clean
            ):
                errors.append(f"{name} JIT cleanliness summary mismatch")
        hardware = document.get("hardware", {})
        if any(
            sample.get("uuid") != hardware.get("uuid")
            for sample in hardware.get("clock_samples", [])
        ):
            errors.append("hardware clock UUID mismatch")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--no-verify-files", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    document = json.loads(args.result.read_text())
    report = audit_result(document, verify_files=not args.no_verify_files)
    report["errors"].extend(
        _extra_errors(document, verify_files=not args.no_verify_files)
    )
    report["valid"] = not report["errors"]
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report["valid"]:
        print(f"VALID default-off control mode={report['mode']}")
    else:
        print("INVALID default-off control")
        for error in report["errors"]:
            print(f"- {error}")
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
