#!/usr/bin/env python3
"""Summarize committed serving-native JSON without crossing the TP4/TP8 boundary."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
CAMPAIGN_ROOT = HERE.parent


def _json_files(inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(set(path.resolve() for path in paths))


def _samples(section: dict[str, Any] | None) -> list[float]:
    if not section:
        return []
    for key in (
        "rank_max_samples_ms",
        "samples_rank_max_ms",
        "raw_rank_max_ms",
        "samples_ms",
    ):
        value = section.get(key)
        if isinstance(value, list) and all(isinstance(item, (int, float)) for item in value):
            return [float(item) for item in value]
    return []


def _median(section: dict[str, Any] | None) -> float | None:
    if not section:
        return None
    for key in ("median_ms", "p50_ms"):
        value = section.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    values = _samples(section)
    return statistics.median(values) if values else None


def _compact(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.9g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def _raw_by_kind(payload: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    raw = payload.get("raw_samples", [])
    if not isinstance(raw, list):
        return []
    return [
        sample
        for sample in raw
        if isinstance(sample, dict) and sample.get("kind") == kind
    ]


def _rank_max_samples(payload: dict[str, Any], kind: str) -> list[float]:
    values = []
    for sample in _raw_by_kind(payload, kind):
        value = sample.get("rank_max_ms")
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _per_rank_samples(payload: dict[str, Any], kind: str) -> list[Any]:
    return [
        sample.get("per_rank_ms", []) for sample in _raw_by_kind(payload, kind)
    ]


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_exact_int(value: Any, expected: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _nearest_rank(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _validate_paired_raw_samples(
    payload: dict[str, Any], *, world_size: Any, repeat_count: Any
) -> dict[str, Any]:
    """Reconstruct a session from the ordered raw samples, failing closed."""
    errors: list[str] = []
    raw_samples = payload.get("raw_samples")
    if not isinstance(world_size, int) or isinstance(world_size, bool) or world_size < 1:
        errors.append("world_size is not a positive integer")
        expected_ranks: list[int] = []
    else:
        expected_ranks = list(range(world_size))
    if (
        not isinstance(repeat_count, int)
        or isinstance(repeat_count, bool)
        or repeat_count < 1
    ):
        errors.append("repeat is not a positive integer")
        expected_sample_count = None
    else:
        expected_sample_count = repeat_count * 2
    if not isinstance(raw_samples, list):
        errors.append("raw_samples is not a list")
        raw_samples = []
    elif expected_sample_count is not None and len(raw_samples) != expected_sample_count:
        errors.append(
            f"raw sample count {len(raw_samples)} != {expected_sample_count}"
        )

    pair_values: dict[int, dict[str, float]] = {}
    reference_values: list[float] = []
    candidate_values: list[float] = []
    reference_per_rank: list[Any] = []
    candidate_per_rank: list[Any] = []
    for sequence, sample in enumerate(raw_samples):
        prefix = f"raw_samples[{sequence}]"
        if not isinstance(sample, dict):
            errors.append(f"{prefix} is not an object")
            continue
        pair_index = sequence // 2
        position = sequence % 2
        expected_order = (
            ("reference", "candidate")
            if pair_index % 2 == 0
            else ("candidate", "reference")
        )
        expected_kind = expected_order[position]
        if not _is_exact_int(sample.get("sequence"), sequence):
            errors.append(f"{prefix}.sequence does not match ordered position")
        if not _is_exact_int(sample.get("pair_index"), pair_index):
            errors.append(f"{prefix}.pair_index does not match ordered pair")
        if not _is_exact_int(sample.get("position"), position):
            errors.append(f"{prefix}.position does not match ordered pair position")
        kind = sample.get("kind")
        if kind != expected_kind:
            errors.append(
                f"{prefix}.kind is {kind!r}, expected alternating {expected_kind!r}"
            )

        per_rank = sample.get("per_rank_ms")
        if not isinstance(per_rank, list) or len(per_rank) != world_size:
            errors.append(f"{prefix}.per_rank_ms does not contain world_size ranks")
            continue
        ranks: list[int] = []
        latencies: list[float] = []
        malformed_rank = False
        for rank_item in per_rank:
            if not isinstance(rank_item, dict):
                malformed_rank = True
                continue
            rank = rank_item.get("rank")
            latency = rank_item.get("latency_ms")
            if not isinstance(rank, int) or isinstance(rank, bool):
                malformed_rank = True
                continue
            if not _is_finite_number(latency) or float(latency) < 0:
                malformed_rank = True
                continue
            ranks.append(rank)
            latencies.append(float(latency))
        if malformed_rank or len(ranks) != world_size:
            errors.append(f"{prefix}.per_rank_ms contains malformed rank samples")
            continue
        if sorted(ranks) != expected_ranks or len(set(ranks)) != world_size:
            errors.append(
                f"{prefix}.per_rank_ms does not contain exactly the expected unique ranks"
            )
            continue
        rank_max = sample.get("rank_max_ms")
        computed_rank_max = max(latencies)
        if not _is_finite_number(rank_max) or float(rank_max) != computed_rank_max:
            errors.append(f"{prefix}.rank_max_ms is not max(per_rank_ms)")
            continue
        if kind not in ("reference", "candidate"):
            continue
        if kind in pair_values.setdefault(pair_index, {}):
            errors.append(f"pair {pair_index} contains duplicate {kind} sample")
            continue
        pair_values[pair_index][kind] = computed_rank_max
        if kind == "reference":
            reference_values.append(computed_rank_max)
            reference_per_rank.append(per_rank)
        else:
            candidate_values.append(computed_rank_max)
            candidate_per_rank.append(per_rank)

    ratios: list[float] = []
    if isinstance(repeat_count, int) and not isinstance(repeat_count, bool):
        for pair_index in range(max(0, repeat_count)):
            pair = pair_values.get(pair_index, {})
            if set(pair) != {"reference", "candidate"}:
                errors.append(
                    f"pair {pair_index} does not contain one reference and one candidate"
                )
                continue
            candidate_latency = pair["candidate"]
            if candidate_latency <= 0:
                errors.append(f"pair {pair_index} candidate latency is not positive")
                continue
            ratio = pair["reference"] / candidate_latency
            if not math.isfinite(ratio):
                errors.append(f"pair {pair_index} speedup is not finite")
                continue
            ratios.append(ratio)

    valid = not errors
    return {
        "valid": valid,
        "errors": errors,
        "reference_values": reference_values if valid else [],
        "candidate_values": candidate_values if valid else [],
        "reference_per_rank": reference_per_rank if valid else [],
        "candidate_per_rank": candidate_per_rank if valid else [],
        "paired_speedups": ratios if valid else [],
        "reference_median": statistics.median(reference_values) if valid else None,
        "candidate_median": statistics.median(candidate_values) if valid else None,
        "speedup_median": statistics.median(ratios) if valid else None,
        "speedup_p10": _nearest_rank(ratios, 0.1) if valid else None,
        "speedup_p90": _nearest_rank(ratios, 0.9) if valid else None,
    }


def _find_bundle_marker(path: Path, marker: str) -> Path | None:
    for parent in (path.parent, *path.parents):
        candidate = parent / marker
        if candidate.is_file():
            return candidate
        if parent == CAMPAIGN_ROOT:
            break
    return None


def _row(path: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    workload = payload.get("workload")
    if not isinstance(workload, dict) or "name" not in workload:
        return None
    world_size = workload.get("world_size")
    if world_size == 4:
        lane = "diagnostic_tp4"
    elif world_size == 8:
        lane = "production_tp8_external"
    else:
        lane = f"other_world_{world_size}"

    reference = payload.get("reference")
    candidate = payload.get("candidate")
    if not isinstance(reference, dict):
        reference = {}
    if not isinstance(candidate, dict):
        candidate = {}

    try:
        relative = path.relative_to(CAMPAIGN_ROOT)
    except ValueError:
        relative = path
    candidate_path = candidate.get("path", "")
    candidate_present = isinstance(candidate_path, str) and bool(
        candidate_path.strip()
    )

    explicit_correctness = payload.get("correctness_contract")
    if explicit_correctness is None:
        explicit_correctness = payload.get("correctness")
    if explicit_correctness is None:
        explicit_correctness = candidate.get("correctness", "not_recorded_in_json")

    metadata = payload.get("metadata", {})
    per_rank_metadata = metadata.get("per_rank", []) if isinstance(metadata, dict) else []
    candidate_metadata = metadata.get("candidate", {}) if isinstance(metadata, dict) else {}
    git_metadata = metadata.get("git", {}) if isinstance(metadata, dict) else {}
    environment = metadata.get("environment", {}) if isinstance(metadata, dict) else {}
    runtime_metadata = metadata.get("runtime", {}) if isinstance(metadata, dict) else {}
    launcher_evidence = (
        metadata.get("launcher_evidence", {}) if isinstance(metadata, dict) else {}
    )
    if not isinstance(candidate_metadata, dict):
        candidate_metadata = {}
    if not isinstance(git_metadata, dict):
        git_metadata = {}
    if not isinstance(environment, dict):
        environment = {}
    if not isinstance(runtime_metadata, dict):
        runtime_metadata = {}
    if not isinstance(launcher_evidence, dict):
        launcher_evidence = {}
    topology_snapshot = launcher_evidence.get("topology", {})
    gpu_snapshot = launcher_evidence.get("gpu_snapshot", {})
    if not isinstance(topology_snapshot, dict):
        topology_snapshot = {}
    if not isinstance(gpu_snapshot, dict):
        gpu_snapshot = {}
    measurement = payload.get("measurement", {})
    if not isinstance(measurement, dict):
        measurement = {}
    warmup_count = measurement.get("warmup")
    repeat_count = measurement.get("repeat")
    session_start = git_metadata.get("session_start", {})
    if not isinstance(session_start, dict):
        session_start = {}
    kh_start = session_start.get("kernel_harness", {})
    sg_start = session_start.get("sglang", {})
    if not isinstance(kh_start, dict):
        kh_start = {}
    if not isinstance(sg_start, dict):
        sg_start = {}
    imports = metadata.get("imports", {}) if isinstance(metadata, dict) else {}
    if not isinstance(imports, dict):
        imports = {}
    harness_sources = (
        metadata.get("harness_sources", {}) if isinstance(metadata, dict) else {}
    )
    if not isinstance(harness_sources, dict):
        harness_sources = {}
    runner_source = harness_sources.get("runner", {})
    workloads_source = harness_sources.get("workloads", {})
    if not isinstance(runner_source, dict):
        runner_source = {}
    if not isinstance(workloads_source, dict):
        workloads_source = {}
    process_scope = measurement.get("process_scope")
    process_scope_ok = process_scope == "one independent torchrun initialization"
    paired_raw = (
        _validate_paired_raw_samples(
            payload, world_size=world_size, repeat_count=repeat_count
        )
        if candidate_present
        else None
    )
    speedup = paired_raw["speedup_median"] if paired_raw is not None else None
    candidate_sha256 = candidate_metadata.get("sha256", "")
    runner_sha256 = runner_source.get("sha256", "")
    workloads_sha256 = workloads_source.get("sha256", "")
    candidate_sha_ok = isinstance(candidate_sha256, str) and bool(
        candidate_sha256.strip()
    )
    harness_sources_ok = all(
        isinstance(value, str) and bool(value.strip())
        for value in (runner_sha256, workloads_sha256)
    )
    runtime_nccl = _compact(runtime_metadata.get("nccl"))
    runtime_torch = _compact(runtime_metadata.get("torch"))
    runtime_torch_cuda = _compact(runtime_metadata.get("torch_cuda"))
    required_imports = ("parallel_state", "pynccl", "dp_attention", "communicator")
    loaded_imports_match = all(
        isinstance(imports.get(name), dict)
        and imports[name].get("loaded") is True
        and imports[name].get("matches_expected") is True
        for name in required_imports
    )
    correctness_dict = (
        explicit_correctness if isinstance(explicit_correctness, dict) else {}
    )
    execution_mode = payload.get(
        "execution_mode", workload.get("execution_mode", "")
    )
    expected_correctness_replays = 3 if execution_mode == "cuda_graph_replay" else 1
    exact_abi_correctness = (
        correctness_dict.get("exact") is True
        and correctness_dict.get("caller_output_alias") is True
        and correctness_dict.get("input_unchanged") is True
        and correctness_dict.get("output_poisoned_before_each_probe") is True
        and correctness_dict.get("replays") == expected_correctness_replays
    )
    graph_correctness = (
        correctness_dict.get("reference_graph_ordering_replays") == 3
        and correctness_dict.get("candidate_graph_ordering_replays") == 3
        if execution_mode == "cuda_graph_replay" and candidate_present
        else True
    )
    expected_ranks = list(range(world_size)) if isinstance(world_size, int) else []
    expected_visible_devices = ",".join(str(rank) for rank in expected_ranks)
    frozen_environment = {
        "CUDA_VISIBLE_DEVICES": expected_visible_devices,
        "CUDA_DEVICE_MAX_CONNECTIONS": "8",
        "CUDA_MODULE_LOADING": "AUTO",
        "SGLANG_GLM52_OPT": "0",
        "SGLANG_DP_USE_GATHERV": "0",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_NVLS_ENABLE": "0",
    }
    frozen_environment_ok = all(
        environment.get(name) == value for name, value in frozen_environment.items()
    ) and all(
        environment.get(name) is None
        for name in (
            "SGLANG_NCCL_SO_PATH",
            "NCCL_GRAPH_MIXING_SUPPORT",
        )
    )
    rank_metadata_ok = (
        len(per_rank_metadata) == world_size
        and sorted(
            item.get("global_rank")
            for item in per_rank_metadata
            if isinstance(item, dict)
        )
        == expected_ranks
        and all(
            isinstance(item, dict)
            and item.get("device_name") == "NVIDIA B200"
            and isinstance(item.get("group"), dict)
            and item["group"].get("world_size") == world_size
            and item["group"].get("ranks") == expected_ranks
            and item["group"].get("torch_distributed_backend") == "nccl"
            for item in per_rank_metadata
        )
    )
    dispatch_state_ok = bool(per_rank_metadata) and all(
        isinstance(item, dict)
        and isinstance(item.get("backend"), dict)
        and (
            item["backend"].get("reference_capture_dispatch_expected")
            == "pynccl_nccl_graph"
            and item["backend"].get("pynccl_object_present") is True
            and item["backend"].get("pynccl_available") is True
            if execution_mode == "cuda_graph_replay"
            else item["backend"].get("reference_capture_dispatch_expected")
            in (
                "torch_distributed_nccl_eager",
                "runtime_selected_group_all_reduce_eager",
            )
        )
        for item in per_rank_metadata
    )
    launcher_evidence_ok = (
        topology_snapshot.get("configured") is True
        and bool(topology_snapshot.get("sha256"))
        and gpu_snapshot.get("configured") is True
        and bool(gpu_snapshot.get("sha256"))
    )
    incomplete_marker = _find_bundle_marker(path, "INCOMPLETE.txt")
    complete_marker = _find_bundle_marker(path, "COMPLETE.txt")
    eligibility_failures: list[str] = []
    if not candidate_present:
        eligibility_failures.append("reference-only result")
    if not isinstance(warmup_count, int) or warmup_count < 5:
        eligibility_failures.append("warmup below 5 or not recorded")
    if not isinstance(repeat_count, int) or repeat_count < 30:
        eligibility_failures.append("repeat below 30 or not recorded")
    if kh_start.get("lines") != [] or sg_start.get("lines") != []:
        eligibility_failures.append("clean pre-session source status not recorded")
    if not process_scope_ok:
        eligibility_failures.append(
            "independent harness process initialization not recorded"
        )
    if not loaded_imports_match:
        eligibility_failures.append(
            "relevant isolated imports not loaded from matching paths"
        )
    if not frozen_environment_ok:
        eligibility_failures.append("frozen production environment mismatch")
    if not rank_metadata_ok:
        eligibility_failures.append("B200 rank/group topology metadata mismatch")
    if not dispatch_state_ok:
        eligibility_failures.append("runtime collective dispatch state mismatch")
    if not launcher_evidence_ok:
        eligibility_failures.append("launcher topology/GPU evidence missing")
    if not runtime_nccl or not runtime_torch or not runtime_torch_cuda:
        eligibility_failures.append("runtime NCCL/Torch/CUDA stack not recorded")
    if not exact_abi_correctness:
        eligibility_failures.append(
            "exact ABI alias/input/poison/replay correctness not recorded"
        )
    if not graph_correctness:
        eligibility_failures.append("three candidate/reference ordering replays missing")
    if candidate.get("applicable", candidate_metadata.get("applicable")) is not True:
        eligibility_failures.append("candidate not explicitly applicable")
    if candidate_present and not candidate.get("effective_backend"):
        eligibility_failures.append("candidate effective backend not recorded")
    if candidate_present and not candidate_sha_ok:
        eligibility_failures.append("candidate SHA256 not recorded")
    if candidate_present and not harness_sources_ok:
        eligibility_failures.append("runner/workloads SHA256 not recorded")
    if paired_raw is not None and not paired_raw["valid"]:
        eligibility_failures.append("paired raw sample validation failed")
    if incomplete_marker is not None:
        eligibility_failures.append(f"incomplete bundle marker: {incomplete_marker}")
    if complete_marker is None:
        eligibility_failures.append("complete bundle marker missing")
    observed_backend = ""
    expected_backend = workload.get("expected_backend", "")
    if per_rank_metadata and isinstance(per_rank_metadata[0], dict):
        backend_metadata = per_rank_metadata[0].get("backend", {})
        observed_backend = backend_metadata.get("reference_observed", "")
        expected_backend = backend_metadata.get(
            "reference_capture_dispatch_expected", expected_backend
        )

    return {
        "artifact": str(relative),
        "session": path.parent.name,
        "workload": workload["name"],
        "phase": workload.get("phase", ""),
        "local_m": workload.get("params", {}).get("local_tokens"),
        "world_size": world_size,
        "evidence_lane": lane,
        "execution_mode": execution_mode,
        "backend_observed": observed_backend,
        "backend_expected": expected_backend,
        "dispatch_state_validated": dispatch_state_ok,
        "reference_p50_ms": (
            paired_raw["reference_median"]
            if paired_raw is not None and paired_raw["valid"]
            else _median(reference)
        ),
        "candidate_p50_ms": (
            paired_raw["candidate_median"]
            if paired_raw is not None and paired_raw["valid"]
            else _median(candidate)
        ),
        "paired_p50_speedup": speedup,
        "paired_p10_speedup": (
            paired_raw["speedup_p10"] if paired_raw is not None else None
        ),
        "paired_p90_speedup": (
            paired_raw["speedup_p90"] if paired_raw is not None else None
        ),
        "passes_3pct_micro_gate": (
            candidate.get("applicable", candidate_metadata.get("applicable")) is True
            and isinstance(speedup, (int, float))
            and speedup >= 1.03
        ) if candidate_present else None,
        "candidate_applicable": candidate.get(
            "applicable", candidate_metadata.get("applicable")
        ),
        "candidate_declared_backend": candidate.get(
            "declared_backend", candidate_metadata.get("declared_backend", "")
        ),
        "candidate_effective_backend": candidate.get("effective_backend", ""),
        "candidate_sha256": candidate_sha256,
        "measurement_warmup": warmup_count,
        "measurement_repeat": repeat_count,
        "measurement_process_scope": process_scope,
        "process_scope_validated": process_scope_ok,
        "correctness_status": (
            "pass" if exact_abi_correctness and graph_correctness else "fail"
        ),
        "exact_abi_correctness_validated": exact_abi_correctness,
        "correctness_contract": explicit_correctness,
        "candidate": candidate_path,
        "kernel_harness_head": git_metadata.get("kernel_harness_head", ""),
        "runner_sha256": runner_sha256,
        "workloads_sha256": workloads_sha256,
        "runtime_nccl": runtime_nccl,
        "runtime_torch": runtime_torch,
        "runtime_torch_cuda": runtime_torch_cuda,
        "topology_sha256": topology_snapshot.get("sha256", ""),
        "gpu_snapshot_sha256": gpu_snapshot.get("sha256", ""),
        "frozen_environment_validated": frozen_environment_ok,
        "rank_metadata_validated": rank_metadata_ok,
        "kernel_harness_status": git_metadata.get("kernel_harness_status", []),
        "sglang_head": git_metadata.get("sglang_head", ""),
        "sglang_status": git_metadata.get("sglang_status", []),
        "kernel_harness_session_start_status": kh_start.get("lines"),
        "sglang_session_start_status": sg_start.get("lines"),
        "loaded_imports_match": loaded_imports_match,
        "required_imports": list(required_imports),
        "paired_raw_samples_validated": (
            paired_raw["valid"] if paired_raw is not None else False
        ),
        "paired_raw_validation_errors": (
            paired_raw["errors"] if paired_raw is not None else []
        ),
        "bundle_complete": complete_marker is not None,
        "bundle_incomplete": incomplete_marker is not None,
        "oracle_session_eligible": not eligibility_failures,
        "oracle_ineligibility_reasons": eligibility_failures,
        "nccl_algo_env": environment.get("NCCL_ALGO"),
        "nccl_proto_env": environment.get("NCCL_PROTO"),
        "reference_rank_max_samples_ms": (
            paired_raw["reference_values"]
            if paired_raw is not None
            else (_rank_max_samples(payload, "reference") or _samples(reference))
        ),
        "candidate_rank_max_samples_ms": (
            paired_raw["candidate_values"] if paired_raw is not None else []
        ),
        "reference_per_rank_samples_ms": (
            paired_raw["reference_per_rank"]
            if paired_raw is not None
            else (
                _per_rank_samples(payload, "reference")
                or reference.get("per_rank_samples_ms", [])
            )
        ),
        "candidate_per_rank_samples_ms": (
            paired_raw["candidate_per_rank"] if paired_raw is not None else []
        ),
        "promotion_eligible": False,
    }


def _oracle_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        harness_signature = (
            f"sources:{row['runner_sha256']}:{row['workloads_sha256']}"
            if row["runner_sha256"] and row["workloads_sha256"]
            else f"legacy-head:{row['kernel_harness_head']}"
        )
        key = (
            row["workload"],
            row["world_size"],
            row["candidate_effective_backend"] or "reference_only",
            row["candidate_sha256"],
            row["nccl_algo_env"] or "auto",
            row["nccl_proto_env"] or "auto",
            row["topology_sha256"],
            harness_signature,
            row["sglang_head"],
            row["runtime_nccl"],
            row["runtime_torch"],
            row["runtime_torch_cuda"],
        )
        grouped.setdefault(key, []).append(row)

    oracle: list[dict[str, Any]] = []
    for key, members in grouped.items():
        eligible_members = [
            row for row in members if row["oracle_session_eligible"]
        ]
        speedups = [
            float(row["paired_p50_speedup"])
            for row in eligible_members
            if isinstance(row["paired_p50_speedup"], (int, float))
        ]
        reference_p50 = [
            float(row["reference_p50_ms"])
            for row in eligible_members
            if isinstance(row["reference_p50_ms"], (int, float))
        ]
        candidate_p50 = [
            float(row["candidate_p50_ms"])
            for row in eligible_members
            if isinstance(row["candidate_p50_ms"], (int, float))
        ]
        paired_sessions = len(speedups)
        local_gate = (
            paired_sessions >= 3
            and all(speedup >= 1.03 for speedup in speedups)
            and all(row["candidate_applicable"] is True for row in eligible_members)
            and all(row["correctness_status"] == "pass" for row in eligible_members)
        )
        oracle.append(
            {
                "workload": key[0],
                "world_size": key[1],
                "evidence_lane": members[0]["evidence_lane"],
                "local_m": members[0]["local_m"],
                "candidate_effective_backend": key[2],
                "candidate_sha256": key[3],
                "nccl_algo_env": key[4],
                "nccl_proto_env": key[5],
                "topology_sha256": key[6],
                "harness_signature": key[7],
                "sglang_head": key[8],
                "runtime_nccl": key[9],
                "runtime_torch": key[10],
                "runtime_torch_cuda": key[11],
                "kernel_harness_heads": sorted(
                    {str(row["kernel_harness_head"]) for row in members}
                ),
                "sessions": len(members),
                "paired_sessions": paired_sessions,
                "oracle_eligible_sessions": len(eligible_members),
                "excluded_sessions": len(members) - len(eligible_members),
                "reference_session_p50_median_ms": (
                    statistics.median(reference_p50) if reference_p50 else None
                ),
                "candidate_session_p50_median_ms": (
                    statistics.median(candidate_p50) if candidate_p50 else None
                ),
                "median_session_paired_speedup": (
                    statistics.median(speedups) if speedups else None
                ),
                "min_session_paired_speedup": min(speedups) if speedups else None,
                "max_session_paired_speedup": max(speedups) if speedups else None,
                "all_candidate_applicable": all(
                    row["candidate_applicable"] is True for row in eligible_members
                ) if eligible_members else False,
                "all_correct": all(
                    row["correctness_status"] == "pass" for row in eligible_members
                ) if eligible_members else False,
                "backend_observed": sorted(
                    {
                        str(row["backend_observed"])
                        for row in members
                        if row["backend_observed"]
                    }
                ),
                "backend_expected": sorted(
                    {str(row["backend_expected"]) for row in members}
                ),
                "kernel_harness_statuses": [
                    row["kernel_harness_status"] for row in members
                ],
                "sglang_statuses": [row["sglang_status"] for row in members],
                "excluded_session_reasons": [
                    {
                        "artifact": row["artifact"],
                        "reasons": row["oracle_ineligibility_reasons"],
                    }
                    for row in members
                    if not row["oracle_session_eligible"]
                ],
                "passes_conservative_local_3_session_gate": local_gate,
                "promotion_eligible": False,
                "artifact_count": len(members),
            }
        )
    return sorted(
        oracle,
        key=lambda row: (
            str(row["workload"]),
            str(row["candidate_effective_backend"]),
            str(row["nccl_algo_env"]),
            str(row["nccl_proto_env"]),
        ),
    )


def _csv(rows: list[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _compact(value) for key, value in row.items()})
    return output.getvalue().rstrip()


def _markdown(
    rows: list[dict[str, Any]], concise_fields: tuple[str, ...] | None = None
) -> str:
    concise_fields = concise_fields or (
        "workload",
        "evidence_lane",
        "session",
        "reference_p50_ms",
        "candidate_p50_ms",
        "paired_p50_speedup",
        "candidate_effective_backend",
        "passes_3pct_micro_gate",
        "oracle_session_eligible",
        "correctness_status",
        "promotion_eligible",
        "artifact",
    )

    def cell(value: Any) -> str:
        return _compact(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(concise_fields) + " |",
        "| " + " | ".join("---" for _ in concise_fields) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(row[field]) for field in concise_fields) + " |"
        for row in rows
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[str(CAMPAIGN_ROOT / "raw")],
        help="JSON file or directory (default: campaign raw/)",
    )
    parser.add_argument("--format", choices=("csv", "markdown", "both"), default="both")
    parser.add_argument(
        "--view", choices=("sessions", "oracle", "both"), default="both"
    )
    args = parser.parse_args()

    try:
        files = _json_files(args.inputs)
    except FileNotFoundError as error:
        parser.error(f"input not found: {error}")

    rows: list[dict[str, Any]] = []
    for path in files:
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            print(f"warning: skipping {path}: {error}", file=sys.stderr)
            continue
        row = _row(path, payload)
        if row is not None:
            rows.append(row)

    if not rows:
        print("no serving-native result JSON found", file=sys.stderr)
        return 1

    rows.sort(key=lambda row: (str(row["workload"]), str(row["session"]), str(row["artifact"])))
    views: list[tuple[str, list[dict[str, Any]], tuple[str, ...] | None]] = []
    if args.view in ("sessions", "both"):
        views.append(("Session rows", rows, None))
    if args.view in ("oracle", "both"):
        views.append(
            (
                "Topology x M x backend oracle",
                _oracle_rows(rows),
                (
                    "workload",
                    "evidence_lane",
                    "world_size",
                    "local_m",
                    "candidate_effective_backend",
                    "sessions",
                    "paired_sessions",
                    "median_session_paired_speedup",
                    "min_session_paired_speedup",
                    "passes_conservative_local_3_session_gate",
                    "promotion_eligible",
                ),
            )
        )

    for view_index, (title, view_rows, fields) in enumerate(views):
        if view_index:
            print()
        print(f"# {title}")
        if args.format in ("csv", "both"):
            if args.format == "both":
                print("## CSV")
            print(_csv(view_rows))
        if args.format == "both":
            print("\n## Markdown")
        if args.format in ("markdown", "both"):
            print(_markdown(view_rows, fields))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
