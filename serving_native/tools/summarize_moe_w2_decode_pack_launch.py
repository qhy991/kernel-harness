#!/usr/bin/env python3
"""Audit and summarize the goal-06 MoE W2 decode campaign without using CUDA.

The input is the external directory written by
``run_moe_w2_decode_pack_launch_campaign.sh``.  Runner JSON is authoritative for
latency.  Nsight Systems exports are inventoried and reduced only as diagnostic
evidence.  This tool intentionally cannot turn single-GPU or EP4 observations
into EP8 production acceptance.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import shlex
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "goal06-campaign-summary-v1"
DIRECT_CANDIDATE_SHA256 = "adf40fbb62acd5c49a26fa4a67889efb0cd1b921ad7373cd2be3017638d50401"
REUSE_CANDIDATE_SHA256 = "3115a04adf44db60ab09b8f164b71b25864807023560d4b3d3ad12326cfb9e93"
REGISTRY_CANDIDATE_SHA256 = "59530cfdd23531524de0152e97c6bc39fc39b54398d461319637dafa60d99109"
STOCK_DEEPEP_SHA256 = "3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"
REGISTRY_CANDIDATE_METADATA = {
    "role": "production_registry_integration_trial",
    "operator": "moe_down_proj",
    "profile": "serving_safe",
    "allowed_decode_m": [16, 32],
    "packed_int32_ue8m0_only": True,
    "overlap_recipe_policy": "wrapper_fails_closed_to_stock",
    "promotion_boundary": "requires_external_ep8_acceptance",
}
FROZEN_MOE_FLAGS = {
    "enable_jit_deepgemm": True,
    "blackwell": True,
    "packed_ue8m0": True,
    "need_tma_scale_adapter": False,
    "use_jit_ep_activation": True,
    "fix_mega_moe_memory": False,
    "swiglu_clamp_fusion": True,
    "masked_gemm_fast_act": False,
    "deepgemm_on_h20": False,
    "blackwell_overlap_shared_experts_outside_sbo": False,
    "glm52_opt_enabled": False,
}
FROZEN_ENVIRONMENT = {
    "DEEPEP_OVERLAY_ROLE": "stock",
    "SGLANG_GLM52_OPT": "0",
    "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
    "SGLANG_DEEPGEMM_PDL": "1",
    "SGLANG_OPT_USE_JIT_EP_ACTIVATION": "1",
    "SGLANG_MASKED_GEMM_FAST_ACT": "0",
    "SGLANG_OPT_FIX_MEGA_MOE_MEMORY": "0",
    "SGLANG_OPT_SWIGLU_CLAMP_FUSION": "1",
    "SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO": "0",
    "SGLANG_DEEPGEMM_ON_H20": "0",
    "SGLANG_DEEPEP_BF16_DISPATCH": "0",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "SGLANG_DEEPEP_LL_COMBINE_SEND_NUM_SMS": "32",
}
MANIFEST_HEADER = (
    "label",
    "phase",
    "topology",
    "evidence_scope",
    "status",
    "exit_code",
    "log",
    "command_file",
)
NSYS_REPORTS = (
    "cuda_gpu_trace",
    "cuda_gpu_kern_sum",
    "cuda_api_sum",
    "cuda_api_trace",
    "cuda_kern_exec_trace",
    "nvtx_gpu_proj_trace",
    "nvtx_pushpop_trace",
)
CORE_NSYS_REPORTS = NSYS_REPORTS[:5]

PLAN_COMPONENTS = (
    "moe_w13_grouped_decode_m16",
    "moe_swiglu_quant_decode_m16",
    "moe_w2_grouped_decode_m16",
    "moe_w13_grouped_decode_m32",
    "moe_swiglu_quant_decode_m32",
    "moe_w2_grouped_decode_m32",
)
PLAN_HANDOFF = (
    "moe_w2_handoff_decode_m16",
    "moe_w2_handoff_decode_m32",
)
PLAN_COMPUTE = (
    "moe_compute_region_decode_m16",
    "moe_compute_region_decode_m32",
)
PLAN_W2 = (
    "moe_w2_grouped_decode_m16",
    "moe_w2_grouped_decode_m32",
)
CURRENT_W2 = (
    "moe_w2_grouped_decode_m16_current_source_m5",
    "moe_w2_grouped_decode_m32_current_source_m9",
)
CURRENT_HANDOFF = (
    "moe_w2_handoff_decode_m16_current_source_m5",
    "moe_w2_handoff_decode_m32_current_source_m9",
)
CURRENT_COMPUTE = (
    "moe_compute_region_decode_m16_current_source_m5",
    "moe_compute_region_decode_m32_current_source_m9",
)
EP4_WORKLOADS = (
    "ep4_deepep_ll_dispatch_decode_m16",
    "ep4_deepep_ll_combine_decode_m16",
    "ep4_deepep_ll_moe_region_decode_m16",
    "ep4_deepep_ll_dispatch_decode_m32",
    "ep4_deepep_ll_combine_decode_m32",
    "ep4_deepep_ll_moe_region_decode_m32",
)
GRAPH_WORKLOADS = PLAN_HANDOFF + PLAN_COMPUTE + CURRENT_HANDOFF + CURRENT_COMPUTE


@dataclass
class Issues:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def error(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")

    def warn(self, where: str, message: str) -> None:
        self.warnings.append(f"{where}: {message}")


@dataclass(frozen=True)
class ManifestRow:
    label: str
    phase: str
    topology: str
    evidence_scope: str
    status: str
    exit_code: str
    log: Path
    command_file: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "p95_ms": ordered[p95_index],
    }


def _percentile_by_runner_contract(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(percentile * len(ordered)) - (1 if percentile >= 0.5 else 0)),
    )
    return ordered[index]


def _close(left: Any, right: Any, *, atol: float = 1e-6) -> bool:
    return (
        isinstance(left, (int, float))
        and isinstance(right, (int, float))
        and math.isfinite(float(left))
        and math.isfinite(float(right))
        and math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=atol)
    )


def _finite_positive_list(value: Any, where: str, issues: Issues) -> list[float]:
    if not isinstance(value, list) or not value:
        issues.error(where, "must be a non-empty list")
        return []
    result: list[float] = []
    for index, item in enumerate(value):
        if not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            issues.error(where, f"sample {index} is not finite numeric data")
        elif float(item) <= 0:
            issues.error(where, f"sample {index} must be positive")
        else:
            result.append(float(item))
    return result


def _expect_summary(
    reported: Any, samples: list[float], where: str, issues: Issues
) -> dict[str, float] | None:
    if not samples:
        return None
    expected = _summary(samples)
    if not isinstance(reported, dict):
        issues.error(where, "summary is not an object")
        return expected
    for key, value in expected.items():
        if not _close(reported.get(key), value):
            issues.error(
                where,
                f"{key}={reported.get(key)!r} does not match raw-sample value {value}",
            )
    return expected


def _expected_inventory() -> dict[str, Any]:
    labels: set[str] = {
        "source_provenance",
        "check_env",
        "workload_catalog",
        "overlap_abi_check",
        "nvidia_smi_topology",
        "nvidia_smi_nvlink",
        "nvidia_smi_state",
        "nvidia_smi_state_end",
        "deepep_runtime_probe",
    }
    benchmark_labels: set[str] = set()
    artifact_contracts: dict[str, dict[str, str]] = {}

    def benchmark(
        label: str, workload: str, phase: str, arm: str = "stock"
    ) -> None:
        benchmark_labels.add(label)
        json_stem = label
        if phase == "baseline":
            for prefix in (
                "component_",
                "handoff_",
                "compute_region_",
                "source_exact_",
                "ep4_",
            ):
                if label.startswith(prefix):
                    json_stem = label[len(prefix) :]
                    break
        artifact_contracts[label] = {
            "schema": "runner",
            "workload": workload,
            "phase": phase,
            "arm": arm,
            "json_file": f"{json_stem}.json",
        }

    for trial in (1, 2, 3):
        suffix = f"_trial{trial}"
        for workload in PLAN_COMPONENTS:
            benchmark(f"component_{workload}{suffix}", workload, "baseline")
        for workload in PLAN_HANDOFF:
            benchmark(f"handoff_{workload}{suffix}", workload, "baseline")
        for workload in PLAN_COMPUTE:
            benchmark(f"compute_region_{workload}{suffix}", workload, "baseline")
        for workload in PLAN_W2:
            benchmark(
                f"direct_{workload}{suffix}",
                workload,
                "paired_attempt",
                "direct_launch_diagnostic",
            )
            benchmark(
                f"registry_{workload}{suffix}",
                workload,
                "paired_integration",
                "registry_integration",
            )
        for workload in CURRENT_W2:
            benchmark(f"source_exact_{workload}{suffix}", workload, "baseline")
            benchmark(
                f"direct_{workload}{suffix}",
                workload,
                "paired_attempt",
                "direct_launch_diagnostic",
            )
            benchmark(
                f"registry_{workload}{suffix}",
                workload,
                "paired_integration",
                "registry_integration",
            )
        for workload in CURRENT_HANDOFF:
            benchmark(f"source_exact_{workload}{suffix}", workload, "baseline")
            benchmark(
                f"direct_{workload}{suffix}",
                workload,
                "paired_attempt",
                "direct_launch_diagnostic",
            )
            benchmark(
                f"reuse_{workload}{suffix}",
                workload,
                "paired_floor",
                "output_reuse_floor_non_concurrency_safe",
            )
            benchmark(
                f"registry_{workload}{suffix}",
                workload,
                "paired_integration",
                "registry_integration",
            )
        for workload in CURRENT_COMPUTE:
            benchmark(f"source_exact_{workload}{suffix}", workload, "baseline")
        for workload in PLAN_HANDOFF:
            benchmark(
                f"direct_{workload}{suffix}",
                workload,
                "paired_attempt",
                "direct_launch_diagnostic",
            )
            benchmark(
                f"reuse_{workload}{suffix}",
                workload,
                "paired_floor",
                "output_reuse_floor_non_concurrency_safe",
            )
            benchmark(
                f"registry_{workload}{suffix}",
                workload,
                "paired_integration",
                "registry_integration",
            )
        for workload in EP4_WORKLOADS:
            benchmark(f"ep4_{workload}{suffix}", workload, "baseline")

    graph_labels: set[str] = set()

    def graph(label: str, workload: str, arm: str = "stock") -> None:
        graph_labels.add(label)
        artifact_contracts[label] = {
            "schema": "graph",
            "workload": workload,
            "phase": "graph_replay",
            "arm": arm,
            "json_file": f"{label}.json",
        }

    for workload in GRAPH_WORKLOADS:
        graph(f"graph_{workload}", workload)
        if workload in PLAN_HANDOFF + CURRENT_HANDOFF:
            graph(
                f"graph_direct_{workload}", workload, "direct_launch_diagnostic"
            )
            graph(
                f"graph_reuse_{workload}",
                workload,
                "output_reuse_floor_non_concurrency_safe",
            )
            graph(f"graph_registry_{workload}", workload, "registry_integration")

    profile_labels: set[str] = set()
    profile_bases: set[str] = set()
    runner_profile_bases: set[str] = set()

    def profile(
        label: str,
        base: str,
        workload: str,
        arm: str = "stock",
        *,
        runner: bool = True,
    ) -> None:
        profile_labels.add(label)
        profile_bases.add(base)
        if runner:
            runner_profile_bases.add(base)
        artifact_contracts[label] = {
            "schema": "runner" if runner else "graph",
            "workload": workload,
            "phase": "profile" if runner else "graph_profile",
            "arm": arm,
            "json_file": f"{label}.json",
        }

    for workload in PLAN_HANDOFF:
        profile(f"nsys_{workload}", workload, workload)
        profile(
            f"nsys_direct_{workload}",
            f"direct_{workload}",
            workload,
            "direct_launch_diagnostic",
        )
        profile(
            f"nsys_reuse_{workload}",
            f"reuse_{workload}",
            workload,
            "output_reuse_floor_non_concurrency_safe",
        )
    for workload in PLAN_COMPUTE:
        profile(f"nsys_{workload}", workload, workload)
    for workload in CURRENT_HANDOFF:
        profile(f"nsys_{workload}", workload, workload)
        profile(
            f"nsys_direct_{workload}",
            f"direct_{workload}",
            workload,
            "direct_launch_diagnostic",
        )
        profile(
            f"nsys_reuse_{workload}",
            f"reuse_{workload}",
            workload,
            "output_reuse_floor_non_concurrency_safe",
        )
        profile(
            f"nsys_registry_{workload}",
            f"registry_{workload}",
            workload,
            "registry_integration",
        )
        profile(
            f"nsys_graph_{workload}",
            f"graph_{workload}",
            workload,
            runner=False,
        )
        profile(
            f"nsys_graph_direct_{workload}",
            f"graph_direct_{workload}",
            workload,
            "direct_launch_diagnostic",
            runner=False,
        )
        profile(
            f"nsys_graph_reuse_{workload}",
            f"graph_reuse_{workload}",
            workload,
            "output_reuse_floor_non_concurrency_safe",
            runner=False,
        )
    for workload in CURRENT_COMPUTE:
        profile(f"nsys_{workload}", workload, workload)
    for workload in EP4_WORKLOADS:
        profile(f"nsys_{workload}", workload, workload)

    stats_labels = {f"nsys_stats_{base}" for base in profile_bases}
    labels |= benchmark_labels | graph_labels | profile_labels | stats_labels
    return {
        "labels": labels,
        "benchmark_labels": benchmark_labels,
        "graph_labels": graph_labels,
        "profile_labels": profile_labels,
        "profile_bases": profile_bases,
        "runner_profile_bases": runner_profile_bases,
        "stats_labels": stats_labels,
        "artifact_contracts": artifact_contracts,
    }


def _resolve_recorded_path(raw: str, campaign_dir: Path) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (campaign_dir / path).resolve()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _parse_manifest(campaign_dir: Path, issues: Issues) -> list[ManifestRow]:
    manifest = campaign_dir / "manifest.tsv"
    if not manifest.is_file():
        issues.error("manifest", f"missing {manifest}")
        return []
    with manifest.open(newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        try:
            header = tuple(next(reader))
        except StopIteration:
            issues.error("manifest", "file is empty")
            return []
        if header != MANIFEST_HEADER:
            issues.error("manifest", f"unexpected header {header!r}")
        rows: list[ManifestRow] = []
        for line_number, values in enumerate(reader, 2):
            if len(values) != len(MANIFEST_HEADER):
                issues.error(
                    "manifest", f"line {line_number} has {len(values)} fields"
                )
                continue
            data = dict(zip(MANIFEST_HEADER, values))
            row = ManifestRow(
                label=data["label"],
                phase=data["phase"],
                topology=data["topology"],
                evidence_scope=data["evidence_scope"],
                status=data["status"],
                exit_code=data["exit_code"],
                log=_resolve_recorded_path(data["log"], campaign_dir),
                command_file=_resolve_recorded_path(data["command_file"], campaign_dir),
            )
            rows.append(row)
    return rows


def _validate_manifest(
    rows: list[ManifestRow], campaign_dir: Path, expected: dict[str, Any], issues: Issues
) -> None:
    labels = [row.label for row in rows]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        issues.error("manifest", f"duplicate labels: {duplicates}")
    actual = set(labels)
    missing = sorted(expected["labels"] - actual)
    unexpected = sorted(actual - expected["labels"])
    if missing:
        issues.error("manifest", f"missing {len(missing)} expected rows: {missing}")
    if unexpected:
        issues.error("manifest", f"unexpected rows: {unexpected}")
    for row in rows:
        where = f"manifest[{row.label}]"
        if row.status != "PASS" or row.exit_code != "0":
            issues.error(where, f"status={row.status}, exit_code={row.exit_code}")
        for kind, path in (("log", row.log), ("command", row.command_file)):
            if not _inside(path, campaign_dir):
                issues.error(where, f"{kind} path escapes campaign directory: {path}")
            elif not path.is_file():
                issues.error(where, f"missing {kind} file: {path}")
        topology = row.topology.lower()
        scope = row.evidence_scope.lower()
        if topology in {"ep8", "tp8", "dp8"} or scope.startswith("production_ep8"):
            issues.error(where, "unsupported production/eight-rank evidence label")
        if row.label.startswith("ep4_") or (
            row.label.startswith("nsys_ep4_") and "stats" not in row.label
        ):
            if row.topology != "ep4" or not scope.startswith("diagnostic_ep4"):
                issues.error(where, "EP4 row is not explicitly diagnostic EP4")


def _json_from_command(row: ManifestRow, issues: Issues) -> Path | None:
    if not row.command_file.is_file():
        return None
    lines = [
        line
        for line in row.command_file.read_text(errors="replace").splitlines()
        if line and not line.startswith("#") and not line.startswith("SKIPPED:")
    ]
    if len(lines) != 1:
        issues.error(row.label, f"expected one recorded command, found {len(lines)}")
        return None
    try:
        tokens = shlex.split(lines[0])
    except ValueError as exc:
        issues.error(row.label, f"cannot parse recorded command: {exc}")
        return None
    json_paths = [Path(token).expanduser() for token in tokens if token.endswith(".json")]
    if not json_paths:
        issues.error(row.label, "recorded command has no JSON output path")
        return None
    path = json_paths[-1]
    return path.resolve() if path.is_absolute() else (row.command_file.parent / path).resolve()


def _load_json(path: Path, where: str, issues: Issues) -> dict[str, Any] | None:
    if not path.is_file():
        issues.error(where, f"missing JSON artifact: {path}")
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        issues.error(where, f"invalid JSON {path}: {exc}")
        return None
    if not isinstance(value, dict):
        issues.error(where, "JSON root is not an object")
        return None
    return value


def _validate_clean_repositories(provenance: Any, where: str, issues: Issues) -> None:
    if not isinstance(provenance, dict):
        issues.error(where, "missing provenance object")
        return
    repositories = provenance.get("repositories")
    if not isinstance(repositories, dict):
        issues.error(where, "missing repository provenance")
        return
    for name in ("kernel_harness", "sglang"):
        repository = repositories.get(name)
        if not isinstance(repository, dict):
            issues.error(where, f"missing {name} repository identity")
        elif repository.get("dirty") is not False or repository.get("status_porcelain") != []:
            issues.error(where, f"{name} provenance is dirty")


def _classify_scope(workload: dict[str, Any], where: str, issues: Issues) -> str:
    world_size = workload.get("world_size")
    scope = workload.get("evidence_scope")
    if not isinstance(scope, str):
        issues.error(where, "workload evidence_scope is missing")
        return "invalid"
    if world_size == 4:
        if not scope.startswith("diagnostic_ep4"):
            issues.error(where, f"world_size=4 has non-diagnostic scope {scope!r}")
        return "ep4_diagnostic_not_production"
    if world_size == 1:
        if scope.startswith("single_gpu_current_sglang"):
            return "single_gpu_current_source_component"
        if scope.startswith("single_gpu_plan_catalog"):
            return "single_gpu_plan_catalog_component"
        issues.error(where, f"world_size=1 has unknown scope {scope!r}")
        return "single_gpu_unclassified"
    if world_size == 8:
        issues.error(where, "EP8 results are outside this four-rank diagnostic campaign")
        return "unsupported_ep8"
    issues.error(where, f"unsupported world_size={world_size!r}")
    return "invalid"


def _expected_candidate(path: Any) -> tuple[str, str] | None:
    name = Path(str(path)).name if path else ""
    if name == "moe_w2_direct_launch.py":
        return "direct_launch_diagnostic", DIRECT_CANDIDATE_SHA256
    if name == "moe_w2_reuse_output_floor.py":
        return "output_reuse_floor_non_concurrency_safe", REUSE_CANDIDATE_SHA256
    if name == "moe_w2_registry_integration.py":
        return "registry_integration", REGISTRY_CANDIDATE_SHA256
    return None


def _validate_registry_hit(
    row: ManifestRow, workload_name: str, where: str, issues: Issues
) -> None:
    if not row.log.is_file():
        return
    bucket = "m16" if "m16" in workload_name else "m32" if "m32" in workload_name else None
    if bucket is None:
        issues.error(where, f"cannot infer registry bucket from {workload_name!r}")
        return
    needle = f"glm52_opt HIT moe_masked:moe_down_proj:decode:{bucket}"
    if needle not in row.log.read_text(errors="replace"):
        issues.error(where, f"registry integration log lacks {needle!r}")


def _validate_scale_contract(
    value: Any,
    *,
    shape: list[int],
    stride: list[int],
    where: str,
    issues: Issues,
) -> None:
    if not isinstance(value, dict):
        issues.error(where, "packed-scale contract is missing")
        return
    expected = {
        "shape": shape,
        "stride": stride,
        "dtype": "torch.int32",
        "logical_granularity_k": 128,
        "packed_scales_per_int32": 4,
        "aligned_mn": shape[1],
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            issues.error(
                where, f"{key}={value.get(key)!r}, expected {expected_value!r}"
            )


def _validate_ep4_region(
    validation: Any,
    *,
    workload_name: str,
    where: str,
    issues: Issues,
) -> None:
    if not isinstance(validation, dict):
        issues.error(where, "EP4 region validation is missing")
        return
    m = 16 if "m16" in workload_name else 32 if "m32" in workload_name else None
    if m is None:
        issues.error(where, f"cannot resolve M bucket from {workload_name!r}")
        return
    required = {
        "status": "pass",
        "scope": "lower_level_eager_no_overlap_ep4_not_production_graph",
        "actual_group_size": 4,
        "global_sent_tokens": m * 4 * 8,
        "global_received_tokens": m * 4 * 8,
        "expected_global_tokens": m * 4 * 8,
        "handle_non_null": True,
        "handle_arity": 5,
        "handle_scalar_contract": [128, 6144, 256],
        "recv_count_bounds": [0, 512],
        "valid_outputs_finite": True,
        "fresh_repeat_allclose_passed": True,
        "fresh_repeat_rtol": 0.02,
        "fresh_repeat_atol": 0.02,
    }
    for key, expected_value in required.items():
        if validation.get(key) != expected_value:
            issues.error(
                where, f"{key}={validation.get(key)!r}, expected {expected_value!r}"
            )
    _validate_scale_contract(
        validation.get("dispatch_scale_contract"),
        shape=[64, 512, 12],
        stride=[6144, 1, 512],
        where=f"{where}.dispatch_scale_contract",
        issues=issues,
    )
    _validate_scale_contract(
        validation.get("w13_weight_scale_contract"),
        shape=[64, 4096, 12],
        stride=[49152, 1, 4096],
        where=f"{where}.w13_weight_scale_contract",
        issues=issues,
    )
    _validate_scale_contract(
        validation.get("w2_activation_scale_contract"),
        shape=[64, 512, 4],
        stride=[2048, 1, 512],
        where=f"{where}.w2_activation_scale_contract",
        issues=issues,
    )
    _validate_scale_contract(
        validation.get("w2_weight_scale_contract"),
        shape=[64, 6144, 4],
        stride=[24576, 1, 6144],
        where=f"{where}.w2_weight_scale_contract",
        issues=issues,
    )


def _validate_rank_samples(
    arm: Any,
    repeat: int,
    world_size: int,
    where: str,
    issues: Issues,
) -> list[float]:
    if not isinstance(arm, dict):
        issues.error(where, "measurement arm is not an object")
        return []
    rank_max = _finite_positive_list(arm.get("rank_max_samples_ms"), where, issues)
    local = arm.get("local_samples_ms_by_rank")
    if len(rank_max) != repeat:
        issues.error(where, f"expected {repeat} rank-max samples, got {len(rank_max)}")
    if not isinstance(local, list) or len(local) != world_size:
        issues.error(where, f"expected local samples for {world_size} ranks")
        return rank_max
    local_by_rank: list[list[float]] = []
    for rank, samples in enumerate(local):
        parsed = _finite_positive_list(samples, f"{where}.rank{rank}", issues)
        if len(parsed) != repeat:
            issues.error(where, f"rank {rank} has {len(parsed)} samples, expected {repeat}")
        local_by_rank.append(parsed)
    if all(len(samples) == repeat for samples in local_by_rank) and len(rank_max) == repeat:
        for index in range(repeat):
            expected = max(samples[index] for samples in local_by_rank)
            if not _close(rank_max[index], expected):
                issues.error(
                    where,
                    f"rank-max sample {index}={rank_max[index]} != local maximum {expected}",
                )
    return rank_max


def _validate_schema3(
    data: dict[str, Any], row: ManifestRow, issues: Issues
) -> dict[str, Any] | None:
    where = row.label
    if data.get("schema_version") != 3:
        issues.error(where, f"expected schema_version 3, got {data.get('schema_version')!r}")
        return None
    workload = data.get("workload")
    if not isinstance(workload, dict):
        issues.error(where, "missing workload object")
        return None
    name = workload.get("name")
    scope = workload.get("evidence_scope")
    if data.get("evidence_scope") != scope:
        issues.error(where, "top-level and workload evidence scopes differ")
    scope_class = _classify_scope(workload, where, issues)
    world_size = workload.get("world_size")
    if not isinstance(world_size, int):
        issues.error(where, "workload world_size is not an integer")
        return None
    is_candidate = data.get("candidate") is not None
    if is_candidate:
        if not row.evidence_scope.startswith("diagnostic_"):
            issues.error(where, "candidate row is not explicitly diagnostic")
    elif row.evidence_scope != scope:
        issues.error(
            where,
            f"manifest scope {row.evidence_scope!r} != runner scope {scope!r}",
        )
    if world_size == 4:
        if row.topology != "ep4" or not row.evidence_scope.startswith("diagnostic_ep4"):
            issues.error(where, "four-rank runner row is not labeled diagnostic EP4")
    elif row.topology not in {
        "single_gpu_plan_catalog_shape",
        "single_gpu_current_sglang_shape",
    }:
        issues.error(where, f"unexpected single-GPU topology {row.topology!r}")

    measurement = data.get("measurement")
    if not isinstance(measurement, dict):
        issues.error(where, "missing measurement object")
        return None
    repeat = measurement.get("repeat")
    if not isinstance(repeat, int) or repeat < 1:
        issues.error(where, f"invalid repeat={repeat!r}")
        return None
    expected_warmup, expected_repeat = (
        (1, 3) if row.phase == "profile" else (3, 10)
    )
    if measurement.get("warmup") != expected_warmup or repeat != expected_repeat:
        issues.error(
            where,
            f"warmup/repeat={measurement.get('warmup')}/{repeat}, expected "
            f"{expected_warmup}/{expected_repeat} for phase {row.phase}",
        )
    if data.get("execution_mode") != "eager_cuda_event":
        issues.error(where, "execution_mode is not eager_cuda_event")
    if measurement.get("rank_order") != list(range(world_size)):
        issues.error(where, "rank_order does not match world_size")
    reference_samples = _validate_rank_samples(
        measurement.get("reference"), repeat, world_size, f"{where}.reference", issues
    )
    reference_summary = _expect_summary(
        data.get("reference"), reference_samples, f"{where}.reference_summary", issues
    )

    orders = measurement.get("sample_order")
    if not isinstance(orders, list) or len(orders) != repeat:
        issues.error(where, "sample_order length does not match repeat")
    else:
        expected_orders = (
            [
                ["reference", "candidate"] if index % 2 == 0 else ["candidate", "reference"]
                for index in range(repeat)
            ]
            if is_candidate
            else [["reference"] for _ in range(repeat)]
        )
        for index, order in enumerate(orders):
            if order != expected_orders[index]:
                issues.error(
                    where,
                    f"sample_order[{index}]={order!r}, expected {expected_orders[index]!r}",
                )
    expected_timing_contract = (
        "interleaved paired A/B; maximum CUDA-event latency across ranks"
        if is_candidate
        else "maximum CUDA-event latency across ranks"
    )
    if data.get("timing_contract") != expected_timing_contract:
        issues.error(where, "timing_contract does not match the measurement arm")

    candidate_samples: list[float] | None = None
    candidate_summary: dict[str, float] | None = None
    candidate = data.get("candidate")
    provenance = data.get("provenance")
    if is_candidate:
        candidate_samples = _validate_rank_samples(
            measurement.get("candidate"),
            repeat,
            world_size,
            f"{where}.candidate",
            issues,
        )
        candidate_summary = _expect_summary(
            candidate, candidate_samples, f"{where}.candidate_summary", issues
        )
        if len(reference_samples) == len(candidate_samples) == repeat:
            ratios = [
                reference / candidate_value
                for reference, candidate_value in zip(reference_samples, candidate_samples)
            ]
            expected_speedup = statistics.median(ratios)
            if not _close(candidate.get("speedup"), expected_speedup):
                issues.error(where, "candidate speedup does not match paired raw samples")
            if candidate.get("passes_3pct_median_gate") is not (
                expected_speedup >= 1.03
            ):
                issues.error(where, "candidate 3% gate flag does not match raw samples")
            p10 = _percentile_by_runner_contract(ratios, 0.1)
            p90 = _percentile_by_runner_contract(ratios, 0.9)
            if not _close(candidate.get("paired_p10_speedup"), p10):
                issues.error(where, "candidate paired_p10_speedup mismatch")
            if not _close(candidate.get("paired_p90_speedup"), p90):
                issues.error(where, "candidate paired_p90_speedup mismatch")
        candidate_file = provenance.get("candidate_file") if isinstance(provenance, dict) else None
        if not isinstance(candidate_file, dict):
            issues.error(where, "candidate provenance is missing")
        else:
            if candidate.get("path") != candidate_file.get("path"):
                issues.error(where, "candidate path differs from provenance")
            if candidate.get("sha256") != candidate_file.get("sha256"):
                issues.error(where, "candidate SHA256 differs from provenance")
            expected_candidate = _expected_candidate(candidate_file.get("path"))
            if expected_candidate is None:
                issues.error(where, f"unrecognized diagnostic candidate {candidate_file.get('path')!r}")
            elif candidate_file.get("sha256") != expected_candidate[1]:
                issues.error(
                    where,
                    f"candidate SHA256 {candidate_file.get('sha256')!r} != fixed "
                    f"{expected_candidate[1]}",
                )
            if expected_candidate is not None and expected_candidate[0] == "registry_integration":
                if provenance.get("candidate_metadata") != REGISTRY_CANDIDATE_METADATA:
                    issues.error(where, "registry candidate metadata differs from the fixed contract")
                _validate_registry_hit(row, str(name), where, issues)
    elif measurement.get("candidate") is not None:
        issues.error(where, "baseline row contains candidate measurements")

    correctness = data.get("correctness")
    if not isinstance(correctness, dict) or correctness.get("reference_completed") is not True:
        issues.error(where, "reference correctness did not complete")
    elif is_candidate and (
        correctness.get("candidate_checked") is not True
        or correctness.get("candidate_passed") is not True
    ):
        issues.error(where, "candidate correctness was not checked and passed")
    if isinstance(correctness, dict):
        needs_fresh = str(name).startswith("moe_w2_") or workload.get("family") in {
            "moe_compute_region",
            "deepep_ll_moe_region",
        }
        expected_fresh = bool(
            needs_fresh
            and (is_candidate or workload.get("family") == "deepep_ll_moe_region")
        )
        if correctness.get("post_timing_fresh_inputs_checked") is not expected_fresh:
            issues.error(
                where,
                "post_timing_fresh_inputs_checked does not match candidate/EP4-region policy",
            )

    if not isinstance(provenance, dict):
        issues.error(where, "missing provenance")
    else:
        if provenance.get("world_size") != world_size:
            issues.error(where, "provenance world_size mismatch")
        if provenance.get("cuda_visible_devices") != "0,1,2,3":
            issues.error(where, "runner was not under the four-GPU lock visibility")
        environment = provenance.get("environment")
        if not isinstance(environment, dict):
            issues.error(where, "frozen production environment is missing")
        else:
            for key, expected_value in FROZEN_ENVIRONMENT.items():
                if environment.get(key) != expected_value:
                    issues.error(
                        where,
                        f"environment {key}={environment.get(key)!r}, expected {expected_value!r}",
                    )
            expected_hit_file = str((row.log.parents[1] / "glm52_opt_hits.json").resolve())
            if environment.get("SGLANG_GLM52_OPT_HIT_FILE") != expected_hit_file:
                issues.error(where, "registry hit-file path is not inside the campaign directory")
        _validate_clean_repositories(provenance, where, issues)
        if workload.get("family") in {
            "moe_grouped_masked",
            "moe_swiglu_quant",
            "moe_w2_handoff",
            "moe_compute_region",
            "deepep_ll_moe_region",
        }:
            flags = provenance.get("resolved_moe_runtime_flags")
            if not isinstance(flags, dict):
                issues.error(where, "resolved MoE runtime flags are missing")
            else:
                for key, expected_value in FROZEN_MOE_FLAGS.items():
                    if flags.get(key) is not expected_value:
                        issues.error(
                            where,
                            f"resolved flag {key}={flags.get(key)!r}, expected {expected_value!r}",
                        )
            pdl = provenance.get("deep_gemm_pdl")
            if not isinstance(pdl, dict) or (
                pdl.get("applicable") is not True
                or pdl.get("requested") is not True
                or pdl.get("applied_before_input_setup_and_timing") is not True
            ):
                issues.error(where, "production-default DeepGEMM PDL policy is not recorded")
        if world_size == 4:
            deep_ep = provenance.get("deep_ep")
            if not isinstance(deep_ep, dict) or deep_ep.get("binary_role") != "stock":
                issues.error(where, "EP4 result does not identify the stock DeepEP binary")
            elif (
                deep_ep.get("extension_sha256") != STOCK_DEEPEP_SHA256
                or deep_ep.get("buffer_group_size") != 4
                or deep_ep.get("runtime_available") is not True
                or deep_ep.get("low_latency_mode") is not True
            ):
                issues.error(where, "EP4 DeepEP runtime/binary identity is not the frozen stock lane")
        if workload.get("family") == "deepep_ll_moe_region":
            validation = provenance.get("ep4_region_validation")
            _validate_ep4_region(
                validation,
                workload_name=str(name),
                where=f"{where}.ep4_region_validation",
                issues=issues,
            )
            per_rank = provenance.get("per_rank")
            if not isinstance(per_rank, list) or len(per_rank) != 4:
                issues.error(where, "EP4 provenance does not contain four rank records")
            else:
                for rank, rank_record in enumerate(per_rank):
                    rank_validation = (
                        rank_record.get("ep4_region_validation")
                        if isinstance(rank_record, dict)
                        else None
                    )
                    _validate_ep4_region(
                        rank_validation,
                        workload_name=str(name),
                        where=f"{where}.per_rank[{rank}].ep4_region_validation",
                        issues=issues,
                    )

    return {
        "label": row.label,
        "phase": row.phase,
        "workload": name,
        "family": workload.get("family"),
        "world_size": world_size,
        "evidence_scope": scope,
        "scope_class": scope_class,
        "candidate": candidate,
        "reference_samples_ms": reference_samples,
        "candidate_samples_ms": candidate_samples,
        "reference_summary": reference_summary,
        "candidate_summary": candidate_summary,
    }


def _validate_graph(
    data: dict[str, Any], row: ManifestRow, issues: Issues
) -> dict[str, Any] | None:
    where = row.label
    if data.get("schema_version") != 2:
        issues.error(where, f"expected graph schema_version 2, got {data.get('schema_version')!r}")
        return None
    if data.get("status") != "pass":
        issues.error(where, f"graph status is {data.get('status')!r}")
    if data.get("scope") != "single_gpu_graph_component_not_deepep_or_ep8_acceptance":
        issues.error(where, "graph scope does not retain its production boundary")
    workload = data.get("workload")
    if not isinstance(workload, dict):
        issues.error(where, "graph report lacks workload")
        return None
    if workload.get("world_size") != 1:
        issues.error(where, "graph report is not a single-GPU component check")
    _classify_scope(workload, where, issues)
    if data.get("workload_evidence_scope") != workload.get("evidence_scope"):
        issues.error(where, "graph workload evidence scopes differ")
    requested = data.get("replays_requested")
    replays = data.get("replays")
    if requested != 5:
        issues.error(where, f"graph replay request is {requested!r}, expected 5")
        requested = 0
    if not isinstance(replays, list) or len(replays) != requested:
        issues.error(where, "graph replay records do not match the request")
        replays = []
    variants: set[int] = set()
    for index, replay in enumerate(replays):
        if not isinstance(replay, dict):
            issues.error(where, f"replay {index} is not an object")
            continue
        variant = replay.get("input_variant")
        if isinstance(variant, int):
            variants.add(variant)
        if replay.get("index") != index or variant != index % 2:
            issues.error(
                where,
                f"replay {index} index/variant is {replay.get('index')!r}/{variant!r}, "
                f"expected {index}/{index % 2}",
            )
        if (
            replay.get("correctness") != "pass"
            or replay.get("output_poisoned_before_replay") is not True
            or replay.get("fresh_stock_eager_oracle") is not True
        ):
            issues.error(where, f"replay {index} did not pass poison/oracle correctness")
        if replay.get("repeated_eager_variant_checked") is True and (
            replay.get("repeated_eager_variant_allclose") is not True
        ):
            issues.error(where, f"replay {index} repeated eager oracle was not stable")
    if variants != {0, 1}:
        issues.error(where, f"graph did not exercise both input variants: {variants}")
    if data.get("input_liveness") != "pass_distinct_variants_produced_distinct_outputs":
        issues.error(where, "graph input/output liveness check did not pass")
    if data.get("comparison_tolerances") != {"rtol": 0.02, "atol": 0.02}:
        issues.error(where, "graph comparison tolerances differ from the fixed contract")
    expected_candidate = row.label.startswith("graph_direct_") or row.label.startswith(
        "graph_reuse_"
    ) or row.label.startswith("graph_registry_") or row.label.startswith(
        "nsys_graph_registry_"
    ) or row.label.startswith("nsys_graph_direct_") or row.label.startswith(
        "nsys_graph_reuse_"
    )
    if data.get("candidate_graph_checked") is not expected_candidate:
        issues.error(where, "candidate_graph_checked does not match manifest label")
    candidate_arm = "stock"
    provenance = data.get("provenance")
    _validate_clean_repositories(provenance, where, issues)
    if isinstance(provenance, dict):
        if provenance.get("world_size") != 1 or provenance.get("cuda_visible_devices") != "0,1,2,3":
            issues.error(where, "graph provenance is not the locked single-GPU component lane")
        environment = provenance.get("environment")
        if not isinstance(environment, dict):
            issues.error(where, "graph frozen production environment is missing")
        else:
            for key, expected_value in FROZEN_ENVIRONMENT.items():
                if environment.get(key) != expected_value:
                    issues.error(
                        where,
                        f"graph environment {key}={environment.get(key)!r}, expected {expected_value!r}",
                    )
            expected_hit_file = str((row.log.parents[1] / "glm52_opt_hits.json").resolve())
            if environment.get("SGLANG_GLM52_OPT_HIT_FILE") != expected_hit_file:
                issues.error(where, "graph registry hit-file path is outside the campaign")
        candidate_file = provenance.get("candidate_file")
        requested_candidate = data.get("candidate_requested")
        if expected_candidate:
            candidate_arm = "missing_candidate"
            if not isinstance(candidate_file, dict):
                issues.error(where, "candidate graph provenance is missing")
            else:
                expected_identity = _expected_candidate(candidate_file.get("path"))
                if expected_identity is not None:
                    candidate_arm = expected_identity[0]
                if expected_identity is None or candidate_file.get("sha256") != expected_identity[1]:
                    issues.error(where, "graph candidate path/SHA does not match a fixed diagnostic arm")
                if expected_identity is not None and expected_identity[0] == "registry_integration":
                    if provenance.get("candidate_metadata") != REGISTRY_CANDIDATE_METADATA:
                        issues.error(where, "graph registry candidate metadata differs from contract")
                    _validate_registry_hit(row, str(workload.get("name")), where, issues)
                if Path(str(requested_candidate)).expanduser().resolve() != Path(
                    str(candidate_file.get("path"))
                ).expanduser().resolve():
                    issues.error(where, "graph candidate request and provenance paths differ")
        elif requested_candidate is not None or candidate_file is not None:
            issues.error(where, "stock graph report unexpectedly contains a candidate")
    return {
        "label": row.label,
        "phase": row.phase,
        "workload": workload.get("name"),
        "evidence_scope": workload.get("evidence_scope"),
        "scope": data.get("scope"),
        "candidate_checked": expected_candidate,
        "candidate_arm": candidate_arm,
        "replays": len(replays),
        "status": data.get("status"),
    }


def _candidate_arm(record: dict[str, Any]) -> str:
    candidate = record.get("candidate")
    if not isinstance(candidate, dict):
        return "stock"
    name = Path(str(candidate.get("path", ""))).name
    if name == "moe_w2_direct_launch.py":
        return "direct_launch_diagnostic"
    if name == "moe_w2_reuse_output_floor.py":
        return "output_reuse_floor_non_concurrency_safe"
    if name == "moe_w2_registry_integration.py":
        return "registry_integration"
    return f"unknown_candidate:{name}"


def _validate_artifact_contract(
    record: dict[str, Any],
    contract: dict[str, str],
    schema: str,
    issues: Issues,
) -> None:
    where = str(record.get("label", "unknown-artifact"))
    actual = {
        "schema": schema,
        "workload": record.get("workload"),
        "phase": record.get("phase"),
        "arm": (
            _candidate_arm(record)
            if schema == "runner"
            else record.get("candidate_arm")
        ),
    }
    for key in ("schema", "workload", "phase", "arm"):
        if actual[key] != contract[key]:
            issues.error(
                where,
                f"artifact contract {key}={actual[key]!r}, expected {contract[key]!r}",
            )


def _pool_benchmarks(records: list[dict[str, Any]], issues: Issues) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str | None], list[dict[str, Any]]] = {}
    for record in records:
        if record["phase"] not in {
            "baseline",
            "paired_attempt",
            "paired_floor",
            "paired_integration",
        }:
            continue
        candidate = record.get("candidate")
        sha256 = candidate.get("sha256") if isinstance(candidate, dict) else None
        groups.setdefault(
            (record["workload"], _candidate_arm(record), sha256), []
        ).append(record)
    output: list[dict[str, Any]] = []
    for (workload, arm, sha256), members in sorted(
        groups.items(), key=lambda item: tuple(str(value) for value in item[0])
    ):
        trial_map: dict[int, dict[str, Any]] = {}
        for member in members:
            match = re.search(r"_trial([123])$", member["label"])
            if match is None:
                issues.error(member["label"], "benchmark label has no trial number")
                continue
            trial = int(match.group(1))
            if trial in trial_map:
                issues.error(workload, f"duplicate trial {trial} for arm {arm}")
            trial_map[trial] = member
        if set(trial_map) != {1, 2, 3}:
            issues.error(workload, f"arm {arm} has trials {sorted(trial_map)}, expected [1, 2, 3]")
        ordered = [trial_map[key] for key in sorted(trial_map)]
        reference = [sample for item in ordered for sample in item["reference_samples_ms"]]
        candidate_lists = [item["candidate_samples_ms"] for item in ordered]
        candidate = (
            [sample for samples in candidate_lists if samples for sample in samples]
            if all(samples is not None for samples in candidate_lists)
            else None
        )
        paired = (
            [
                ref / cand
                for item in ordered
                for ref, cand in zip(
                    item["reference_samples_ms"], item["candidate_samples_ms"] or []
                )
            ]
            if candidate is not None
            else None
        )
        trial_summaries = []
        for trial, item in sorted(trial_map.items()):
            trial_summaries.append(
                {
                    "trial": trial,
                    "reference": item["reference_summary"],
                    "candidate": item["candidate_summary"],
                    "paired_speedup_median": (
                        statistics.median(
                            ref / cand
                            for ref, cand in zip(
                                item["reference_samples_ms"],
                                item["candidate_samples_ms"] or [],
                            )
                        )
                        if item["candidate_samples_ms"] is not None
                        else None
                    ),
                }
            )
        row = {
            "workload": workload,
            "family": ordered[0]["family"] if ordered else None,
            "arm": arm,
            "candidate_sha256": sha256,
            "evidence_scope": ordered[0]["evidence_scope"] if ordered else None,
            "scope_class": ordered[0]["scope_class"] if ordered else None,
            "trials": sorted(trial_map),
            "raw_reference_samples_ms": reference,
            "raw_candidate_samples_ms": candidate,
            "raw_paired_speedups": paired,
            "reference_pooled_p50_ms": statistics.median(reference) if reference else None,
            "reference_pooled_p95_ms": (
                _percentile_by_runner_contract(reference, 0.95) if reference else None
            ),
            "candidate_pooled_p50_ms": statistics.median(candidate) if candidate else None,
            "candidate_pooled_p95_ms": (
                _percentile_by_runner_contract(candidate, 0.95) if candidate else None
            ),
            "paired_speedup_p50": statistics.median(paired) if paired else None,
            "paired_speedup_p10": (
                _percentile_by_runner_contract(paired, 0.1) if paired else None
            ),
            "paired_speedup_min": min(paired) if paired else None,
            "passes_3pct_pooled_median": (
                statistics.median(paired) >= 1.03 if paired else None
            ),
            "trial_summaries": trial_summaries,
            "promotion_eligible": False,
            "promotion_boundary": (
                "single-GPU/EP4 diagnostic only; lacks EP8 overlap, production graph, "
                "full-region, and end-to-end acceptance"
            ),
        }
        output.append(row)
    if len(output) != 42:
        issues.error("benchmark pooling", f"expected 42 workload/arm/SHA groups, got {len(output)}")
    return output


def _find_header(fieldnames: Iterable[str], *needles: str) -> str | None:
    for field in fieldnames:
        normalized = re.sub(r"[^a-z0-9]+", " ", field.lower()).strip()
        if all(needle in normalized for needle in needles):
            return field
    return None


def _normalize_nvtx_name(value: Any) -> str:
    # Nsight Systems' built-in push/pop and GPU-projection reports prefix
    # ranges in the unnamed NVTX domain with ``:``.  Torch's emitted range
    # name itself does not contain that byte.
    return str(value).lstrip(":")


def _reduce_nvtx(path: Path, issues: Issues) -> dict[str, Any]:
    where = f"profiler[{path.name}]"
    try:
        with path.open(newline="", errors="replace") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames or []
            name_field = _find_header(fields, "name")
            duration_field = _find_header(fields, "projected", "duration")
            if name_field is None:
                issues.warn(where, "cannot identify NVTX range-name column")
                return {"measure_range_count": 0, "range_names": []}
            rows: list[tuple[dict[str, str], str]] = []
            registry_ranges: set[str] = set()
            for row in reader:
                name = _normalize_nvtx_name(row.get(name_field, ""))
                if name.startswith("serving_native.measure."):
                    rows.append((row, name))
                if name.startswith("glm52_opt/moe_masked/moe_down_proj/decode/m"):
                    registry_ranges.add(name)
    except OSError as exc:
        issues.error(where, f"cannot read CSV: {exc}")
        return {"measure_range_count": 0, "range_names": []}
    durations: list[float] = []
    if duration_field is not None:
        for row, _ in rows:
            raw = str(row.get(duration_field, "")).replace(",", "").strip()
            try:
                durations.append(float(raw))
            except ValueError:
                pass
    unit_match = re.search(r"\(([^)]+)\)", duration_field or "")
    return {
        "measure_range_count": len(rows),
        "range_names": sorted({name for _, name in rows}),
        "registry_range_names": sorted(registry_ranges),
        "projected_duration_raw_total": sum(durations) if durations else None,
        "projected_duration_header_unit": unit_match.group(1) if unit_match else None,
        "authority": "diagnostic_only_not_used_for_latency_claims",
    }


def _csv_number(value: Any) -> float | None:
    raw = str(value if value is not None else "").replace(",", "").strip()
    if not raw:
        return None
    try:
        result = float(raw)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _read_csv(path: Path, where: str, issues: Issues) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(newline="", errors="replace") as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames or []
            return fields, list(reader)
    except OSError as exc:
        issues.error(where, f"cannot read {path}: {exc}")
        return [], []


def _correlate_profile_windows(
    base: str, csv_paths: dict[str, Path], issues: Issues
) -> dict[str, Any]:
    """Correlate runner NVTX sample windows with CUDA API and kernel traces.

    Nsight Systems' built-in reports document all timestamps and durations here
    as nanoseconds.  PID plus timestamp containment is used deliberately; no
    cross-process or name-only association is allowed.
    """

    required = ("nvtx_pushpop_trace", "cuda_api_trace", "cuda_kern_exec_trace")
    if any(not csv_paths[name].is_file() for name in required):
        return {
            "status": "unavailable",
            "reason": "one or more correlation CSVs are missing",
            "samples": [],
        }
    where = f"profiler[{base}].correlation"
    nvtx_fields, nvtx_rows = _read_csv(csv_paths["nvtx_pushpop_trace"], where, issues)
    api_fields, api_rows = _read_csv(csv_paths["cuda_api_trace"], where, issues)
    kernel_fields, kernel_rows = _read_csv(csv_paths["cuda_kern_exec_trace"], where, issues)

    nvtx_start = _find_header(nvtx_fields, "start")
    nvtx_end = _find_header(nvtx_fields, "end")
    nvtx_name = _find_header(nvtx_fields, "name")
    nvtx_pid = _find_header(nvtx_fields, "pid")
    api_start = _find_header(api_fields, "start")
    api_duration = _find_header(api_fields, "duration")
    api_name = _find_header(api_fields, "name")
    api_pid = _find_header(api_fields, "pid")
    kern_api_start = _find_header(kernel_fields, "api", "start")
    kern_api_duration = _find_header(kernel_fields, "api", "dur")
    kern_queue_start = _find_header(kernel_fields, "queue", "start")
    kern_queue_duration = _find_header(kernel_fields, "queue", "dur")
    kern_start = _find_header(kernel_fields, "kernel", "start")
    kern_duration = _find_header(kernel_fields, "kernel", "dur")
    kern_total_duration = _find_header(kernel_fields, "total", "dur")
    kern_pid = _find_header(kernel_fields, "pid")
    kern_name = _find_header(kernel_fields, "kernel", "name")
    kern_api_name = _find_header(kernel_fields, "api", "function")
    columns = {
        "nvtx_start": nvtx_start,
        "nvtx_end": nvtx_end,
        "nvtx_name": nvtx_name,
        "nvtx_pid": nvtx_pid,
        "api_start": api_start,
        "api_duration": api_duration,
        "api_name": api_name,
        "api_pid": api_pid,
        "kern_api_start": kern_api_start,
        "kern_api_duration": kern_api_duration,
        "kern_queue_start": kern_queue_start,
        "kern_queue_duration": kern_queue_duration,
        "kern_start": kern_start,
        "kern_duration": kern_duration,
        "kern_total_duration": kern_total_duration,
        "kern_pid": kern_pid,
        "kern_name": kern_name,
        "kern_api_name": kern_api_name,
    }
    required_columns = (
        "nvtx_start",
        "nvtx_end",
        "nvtx_name",
        "nvtx_pid",
        "api_start",
        "api_duration",
        "api_name",
        "api_pid",
        "kern_api_start",
        "kern_api_duration",
        "kern_start",
        "kern_duration",
        "kern_pid",
        "kern_name",
    )
    missing = [key for key in required_columns if columns[key] is None]
    if missing:
        issues.error(where, f"cannot identify required CSV columns: {missing}")
        return {"status": "invalid_columns", "columns": columns, "samples": []}

    windows: list[tuple[float, float, str, str]] = []
    for row in nvtx_rows:
        name = _normalize_nvtx_name(row.get(nvtx_name, ""))
        start = _csv_number(row.get(nvtx_start))
        end = _csv_number(row.get(nvtx_end))
        pid = str(row.get(nvtx_pid, "")).strip()
        if name.startswith("serving_native.measure.") and start is not None and end is not None:
            windows.append((start, end, name, pid))
    windows.sort(key=lambda value: (value[3], value[0], value[2]))

    samples = []
    for start, end, name, pid in windows:
        selected_apis = []
        for row in api_rows:
            event_start = _csv_number(row.get(api_start))
            if (
                str(row.get(api_pid, "")).strip() == pid
                and event_start is not None
                and start <= event_start <= end
            ):
                selected_apis.append(row)
        selected_kernels = []
        for row in kernel_rows:
            launch_start = _csv_number(row.get(kern_api_start))
            execution_start = _csv_number(row.get(kern_start))
            execution_duration = _csv_number(row.get(kern_duration)) or 0.0
            execution_end = (
                execution_start + execution_duration
                if execution_start is not None
                else None
            )
            in_window = (
                launch_start is not None and start <= launch_start <= end
            ) or (
                execution_start is not None
                and execution_end is not None
                and execution_start <= end
                and execution_end >= start
            )
            if str(row.get(kern_pid, "")).strip() == pid and in_window:
                selected_kernels.append(row)
        selected_kernels.sort(
            key=lambda row: _csv_number(row.get(kern_start)) or float("inf")
        )

        allocation_counts: dict[str, int] = {}
        api_duration_sum = 0.0
        for row in selected_apis:
            function = str(row.get(api_name, ""))
            duration = _csv_number(row.get(api_duration)) or 0.0
            api_duration_sum += duration
            if function.startswith("cudaMalloc") or function.startswith("cudaFree"):
                allocation_counts[function] = allocation_counts.get(function, 0) + 1

        kernel_details = []
        signed_gaps: list[float] = []
        prior_end: float | None = None
        for row in selected_kernels:
            execution_start = _csv_number(row.get(kern_start))
            execution_duration = _csv_number(row.get(kern_duration)) or 0.0
            if prior_end is not None and execution_start is not None:
                signed_gaps.append(execution_start - prior_end)
            if execution_start is not None:
                prior_end = max(prior_end or execution_start, execution_start + execution_duration)
            kernel_details.append(
                {
                    "kernel_name": str(row.get(kern_name, "")),
                    "api_function": (
                        str(row.get(kern_api_name, "")) if kern_api_name else None
                    ),
                    "api_start_ns": _csv_number(row.get(kern_api_start)),
                    "api_duration_ns": _csv_number(row.get(kern_api_duration)),
                    "queue_start_ns": (
                        _csv_number(row.get(kern_queue_start)) if kern_queue_start else None
                    ),
                    "queue_duration_ns": (
                        _csv_number(row.get(kern_queue_duration))
                        if kern_queue_duration
                        else None
                    ),
                    "kernel_start_ns": execution_start,
                    "kernel_duration_ns": execution_duration,
                    "total_duration_ns": (
                        _csv_number(row.get(kern_total_duration))
                        if kern_total_duration
                        else None
                    ),
                }
            )
        samples.append(
            {
                "range_name": name,
                "pid": pid,
                "start_ns": start,
                "end_ns": end,
                "duration_ns": end - start,
                "cuda_api_call_count": len(selected_apis),
                "cuda_api_duration_sum_ns": api_duration_sum,
                "allocation_api_counts": dict(sorted(allocation_counts.items())),
                "allocation_api_call_count": sum(allocation_counts.values()),
                "ordered_kernel_sequence": [
                    detail["kernel_name"] for detail in kernel_details
                ],
                "kernel_launches": kernel_details,
                "kernel_api_duration_sum_ns": sum(
                    detail["api_duration_ns"] or 0.0 for detail in kernel_details
                ),
                "kernel_queue_duration_sum_ns": sum(
                    detail["queue_duration_ns"] or 0.0 for detail in kernel_details
                ),
                "kernel_execution_duration_sum_ns": sum(
                    detail["kernel_duration_ns"] or 0.0 for detail in kernel_details
                ),
                "signed_inter_kernel_deltas_ns": signed_gaps,
                "positive_inter_kernel_gaps_ns": [max(0.0, gap) for gap in signed_gaps],
                "positive_inter_kernel_gap_sum_ns": sum(max(0.0, gap) for gap in signed_gaps),
            }
        )
    return {
        "status": "pass",
        "join_contract": "same PID and timestamp containment/overlap",
        "time_unit": "ns (Nsight Systems built-in report default)",
        "authority": "diagnostic_only_not_runner_latency",
        "sample_count": len(samples),
        "samples": samples,
    }


def _profiler_inventory(
    campaign_dir: Path, expected: dict[str, Any], issues: Issues
) -> dict[str, Any]:
    profiles = campaign_dir / "profiles"
    stats = profiles / "stats"
    entries = []
    for base in sorted(expected["profile_bases"]):
        report = profiles / f"{base}.nsys-rep"
        if not report.is_file():
            issues.error(f"profiler[{base}]", f"missing report {report}")
        csv_paths = {name: stats / f"{base}_{name}.csv" for name in NSYS_REPORTS}
        missing_core = [name for name in CORE_NSYS_REPORTS if not csv_paths[name].is_file()]
        if missing_core:
            issues.error(f"profiler[{base}]", f"missing core stats exports {missing_core}")
        missing_optional = [
            name for name in NSYS_REPORTS[5:] if not csv_paths[name].is_file()
        ]
        # Graph-check programs do not emit the runner's measured-sample NVTX ranges.
        if base in expected["runner_profile_bases"] and missing_optional:
            issues.error(f"profiler[{base}]", f"missing runner NVTX exports {missing_optional}")
        elif missing_optional:
            issues.warn(f"profiler[{base}]", f"graph profile lacks optional NVTX exports {missing_optional}")
        nvtx = (
            _reduce_nvtx(csv_paths["nvtx_gpu_proj_trace"], issues)
            if csv_paths["nvtx_gpu_proj_trace"].is_file()
            else {"measure_range_count": 0, "range_names": []}
        )
        if base in expected["runner_profile_bases"] and nvtx["measure_range_count"] < 3:
            issues.error(
                f"profiler[{base}]",
                "fewer than three projected serving_native.measure ranges",
            )
        if base.startswith("registry_"):
            bucket = "m16" if "m16" in base else "m32" if "m32" in base else None
            expected_registry_range = (
                f"glm52_opt/moe_masked/moe_down_proj/decode/{bucket}"
                if bucket is not None
                else None
            )
            if expected_registry_range is None or expected_registry_range not in nvtx.get(
                "registry_range_names", []
            ):
                issues.error(
                    f"profiler[{base}]",
                    f"missing projected registry range {expected_registry_range!r}",
                )
        correlation = (
            _correlate_profile_windows(base, csv_paths, issues)
            if base in expected["runner_profile_bases"]
            else {
                "status": "not_applicable",
                "reason": "graph checker does not emit runner measured-sample NVTX ranges",
                "samples": [],
            }
        )
        minimum_windows = 6 if base.startswith(("direct_", "reuse_", "registry_")) else 3
        if (
            base in expected["runner_profile_bases"]
            and correlation.get("sample_count", 0) < minimum_windows
        ):
            issues.error(
                f"profiler[{base}]",
                f"correlated {correlation.get('sample_count', 0)} sample windows, "
                f"expected at least {minimum_windows}",
            )
        entries.append(
            {
                "base": base,
                "nsys_report": str(report),
                "nsys_report_size_bytes": report.stat().st_size if report.is_file() else None,
                "nsys_report_sha256": _sha256(report) if report.is_file() else None,
                "stats_csv": {
                    name: (
                        {
                            "path": str(path),
                            "size_bytes": path.stat().st_size,
                            "sha256": _sha256(path),
                        }
                        if path.is_file()
                        else None
                    )
                    for name, path in csv_paths.items()
                },
                "nvtx_measured_ranges": nvtx,
                "sample_window_correlation": correlation,
            }
        )
    actual_reports = sorted(path.name for path in profiles.glob("*.nsys-rep")) if profiles.is_dir() else []
    expected_reports = sorted(f"{base}.nsys-rep" for base in expected["profile_bases"])
    unexpected = sorted(set(actual_reports) - set(expected_reports))
    if unexpected:
        issues.error("profiler", f"unexpected reports retained in inventory: {unexpected}")
    expected_stats = {
        f"{base}_{report}.csv"
        for base in expected["profile_bases"]
        for report in NSYS_REPORTS
    }
    actual_stats = {path.name for path in stats.glob("*.csv")} if stats.is_dir() else set()
    unexpected_stats = sorted(actual_stats - expected_stats)
    if unexpected_stats:
        issues.error(
            "profiler",
            f"unexpected stats CSVs retained in inventory: {unexpected_stats}",
        )
    return {
        "authority": "diagnostic_only; runner CUDA-event JSON is latency authority",
        "expected_report_count": len(expected_reports),
        "present_report_count": sum(
            (profiles / name).is_file() for name in expected_reports
        ),
        "unexpected_reports": unexpected,
        "unexpected_stats_csv": unexpected_stats,
        "entries": entries,
    }


def _validate_auxiliary(campaign_dir: Path, rows: list[ManifestRow], issues: Issues) -> dict[str, Any]:
    by_label = {row.label: row for row in rows}
    auxiliary: dict[str, Any] = {}
    overlap = campaign_dir / "results" / "overlap_abi_check.json"
    data = _load_json(overlap, "overlap_abi_check", issues)
    if data is not None:
        if data.get("schema_version") != 1 or data.get("status") != "pass":
            issues.error("overlap_abi_check", "ABI/recipe/return report did not pass")
        tests = data.get("tests")
        if not isinstance(tests, list) or len(tests) != 4 or any(
            test.get("status") != "pass" for test in tests if isinstance(test, dict)
        ):
            issues.error("overlap_abi_check", "expected four passing ABI tests")
        auxiliary["overlap_abi"] = data
    runtime_probe = campaign_dir / "runtime_probe.json"
    data = _load_json(runtime_probe, "deepep_runtime_probe", issues)
    if data is not None:
        if (
            data.get("schema_version") != 1
            or data.get("cuda_visible_devices") != "0,1,2,3"
            or data.get("visible_device_count") != 4
            or data.get("cuda_available") is not True
        ):
            issues.error("deepep_runtime_probe", "runtime probe does not prove locked four-GPU visibility")
        auxiliary["deepep_runtime_probe"] = data
    source_row = by_label.get("source_provenance")
    if source_row and source_row.log.is_file():
        text = source_row.log.read_text(errors="replace")
        for begin, end, name in (
            ("kernel_harness_status_begin", "kernel_harness_status_end", "Kernel-Harness"),
            ("sglang_status_begin", "sglang_status_end", "SGLang"),
        ):
            match = re.search(re.escape(begin) + r"\n(.*?)" + re.escape(end), text, re.S)
            if match is None or match.group(1).strip():
                issues.error("source_provenance", f"{name} was not recorded clean")
        if "cuda_visible_devices=0,1,2,3" not in text:
            issues.error("source_provenance", "four-GPU visibility is not recorded")
        if "stock_deepep_overlay_available=1" not in text:
            issues.error("source_provenance", "stock DeepEP overlay was unavailable")
        auxiliary["source_provenance_log"] = str(source_row.log)
    summary_path = campaign_dir / "summary.txt"
    if not summary_path.is_file():
        issues.error("summary.txt", "campaign summary.txt is missing")
    else:
        fields: dict[str, str] = {}
        for line in summary_path.read_text(errors="replace").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value
        expected_summary = {
            "failures": "0",
            "skipped": "0",
            "manifest": str((campaign_dir / "manifest.tsv").resolve()),
            "topology_policy": "EP4 rows are diagnostics only; EP8 acceptance remains external",
        }
        for key, expected_value in expected_summary.items():
            if fields.get(key) != expected_value:
                issues.error(
                    "summary.txt",
                    f"{key}={fields.get(key)!r}, expected {expected_value!r}",
                )
        auxiliary["campaign_summary_txt"] = {
            "path": str(summary_path),
            "sha256": _sha256(summary_path),
            "fields": fields,
        }
    return auxiliary


def summarize(campaign_dir: Path) -> tuple[dict[str, Any], Issues]:
    campaign_dir = campaign_dir.expanduser().resolve()
    issues = Issues()
    expected = _expected_inventory()
    rows = _parse_manifest(campaign_dir, issues)
    _validate_manifest(rows, campaign_dir, expected, issues)

    benchmark_records: list[dict[str, Any]] = []
    graph_records: list[dict[str, Any]] = []
    artifact_paths: list[Path] = []
    artifact_path_labels: dict[Path, list[str]] = {}
    for row in rows:
        if row.label not in (
            expected["benchmark_labels"]
            | expected["graph_labels"]
            | expected["profile_labels"]
        ):
            continue
        path = _json_from_command(row, issues)
        if path is None:
            continue
        contract = expected["artifact_contracts"].get(row.label)
        if contract is None:
            issues.error(row.label, "artifact has no fixed label contract")
            continue
        expected_path = (campaign_dir / "results" / contract["json_file"]).resolve()
        if path != expected_path:
            issues.error(
                row.label,
                f"JSON path {path} != fixed per-label path {expected_path}",
            )
        if not _inside(path, campaign_dir):
            issues.error(row.label, f"JSON artifact escapes campaign directory: {path}")
            continue
        artifact_paths.append(path)
        artifact_path_labels.setdefault(path, []).append(row.label)
        data = _load_json(path, row.label, issues)
        if data is None:
            continue
        if row.phase in {"graph_replay", "graph_profile"}:
            record = _validate_graph(data, row, issues)
            if record is not None:
                _validate_artifact_contract(record, contract, "graph", issues)
                graph_records.append(record)
        else:
            record = _validate_schema3(data, row, issues)
            if record is not None:
                _validate_artifact_contract(record, contract, "runner", issues)
                benchmark_records.append(record)

    duplicate_artifacts = {
        str(path): labels
        for path, labels in artifact_path_labels.items()
        if len(labels) != 1
    }
    if duplicate_artifacts:
        issues.error(
            "JSON artifacts",
            f"multiple manifest labels reuse JSON paths: {duplicate_artifacts}",
        )
    if len(artifact_paths) != 176 or len(set(artifact_paths)) != 176:
        issues.error(
            "JSON artifacts",
            f"expected 176 distinct per-label JSON paths, got "
            f"{len(artifact_paths)} paths/{len(set(artifact_paths))} distinct",
        )

    if len(benchmark_records) != 150:
        # 126 trial rows plus 24 non-graph profiler runner rows.
        issues.error("runner artifacts", f"expected 150 schema-3 reports, got {len(benchmark_records)}")
    if len(graph_records) != 26:
        # 20 graph checks plus six graph-profile checks.
        issues.error("graph artifacts", f"expected 26 schema-2 reports, got {len(graph_records)}")
    pooled = _pool_benchmarks(benchmark_records, issues)
    profiler = _profiler_inventory(campaign_dir, expected, issues)
    auxiliary = _validate_auxiliary(campaign_dir, rows, issues)

    ep4_records = [record for record in benchmark_records if record["world_size"] == 4]
    ep4_scopes = sorted({record["evidence_scope"] for record in ep4_records})
    if any(record["scope_class"] != "ep4_diagnostic_not_production" for record in ep4_records):
        issues.error("EP4 evidence", "one or more four-rank records escaped diagnostic scope")

    manifest_path = campaign_dir / "manifest.tsv"
    validation_status = "pass" if not issues.errors else "fail"
    report = {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "campaign_dir": str(campaign_dir),
        "validation": {
            "status": validation_status,
            "error_count": len(issues.errors),
            "warning_count": len(issues.warnings),
            "errors": issues.errors,
            "warnings": issues.warnings,
        },
        "inventory": {
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
            "expected_manifest_rows": len(expected["labels"]),
            "observed_manifest_rows": len(rows),
            "schema3_runner_reports": len(benchmark_records),
            "schema2_graph_reports": len(graph_records),
            "json_artifacts": [
                {
                    "path": str(path),
                    "sha256": _sha256(path) if path.is_file() else None,
                }
                for path in sorted(set(artifact_paths))
            ],
        },
        "latency_authority": (
            "schema-3 measurement.*.rank_max_samples_ms pooled from raw samples; "
            "trial medians are never averaged"
        ),
        "overhead_and_floor_table": pooled,
        "graph_checks": graph_records,
        "ep4_diagnostics": {
            "record_count": len(ep4_records),
            "evidence_scopes": ep4_scopes,
            "explicitly_not_ep8": True,
            "production_acceptance_value": "none",
        },
        "profiler": profiler,
        "auxiliary_checks": auxiliary,
        "production_evidence": {
            "ep8_trace_present": False,
            "ep8_dispatch_combine_baselines_present": False,
            "production_decode_graph_present": False,
            "full_overlapped_region_present": False,
            "sglang_end_to_end_present": False,
            "inference_policy": "never infer EP8/TP8/DP8 evidence from single-GPU or EP4 rows",
        },
        "disposition": {
            "status": "stock_fallback_required",
            "candidate_promotion_allowed": False,
            "exact_bucket_policy": {
                "M16": "stock",
                "M32": "stock",
                "all_other_buckets": "stock",
            },
            "reason": (
                "This campaign contains component and EP4 diagnostic evidence only. "
                "No candidate may be promoted without external EP8 overlap, production "
                "DecodeCudaGraphRunner, full-region, and end-to-end acceptance."
            ),
        },
    }
    return report, issues


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    validation = report["validation"]
    inventory = report["inventory"]
    lines = [
        "# Goal 06 campaign summary",
        "",
        f"Validation: **{validation['status']}** "
        f"({validation['error_count']} errors, {validation['warning_count']} warnings).",
        "",
        "Disposition: **stock fallback required for M16, M32, and every other bucket**. "
        "Single-GPU and EP4 rows are diagnostic only; this report contains no EP8, "
        "production graph, full-overlap-region, or end-to-end acceptance evidence.",
        "",
        f"Manifest rows: {inventory['observed_manifest_rows']} / "
        f"{inventory['expected_manifest_rows']}; schema-3 reports: "
        f"{inventory['schema3_runner_reports']}; schema-2 graph reports: "
        f"{inventory['schema2_graph_reports']}.",
        "",
        "## Overhead and floor measurements",
        "",
        "Raw rank-max CUDA-event samples from all three trials are pooled; medians "
        "are not averaged. Candidate arms remain non-promotable diagnostics.",
        "",
        "| workload | arm | scope | ref p50 ms | cand p50 ms | paired p50 | paired min |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in report["overhead_and_floor_table"]:
        lines.append(
            f"| {row['workload']} | {row['arm']} | {row['scope_class']} | "
            f"{_fmt(row['reference_pooled_p50_ms'])} | "
            f"{_fmt(row['candidate_pooled_p50_ms'])} | "
            f"{_fmt(row['paired_speedup_p50'])} | {_fmt(row['paired_speedup_min'])} |"
        )
    profiler = report["profiler"]
    lines += [
        "",
        "## Graph, EP4, and profiler inventory",
        "",
        f"Graph reports: {len(report['graph_checks'])}. EP4 schema-3 records: "
        f"{report['ep4_diagnostics']['record_count']}. Nsight Systems reports: "
        f"{profiler['present_report_count']} / {profiler['expected_report_count']}.",
        "Profiler exports are diagnostic only; they are not substituted for runner latency.",
    ]
    if validation["errors"]:
        lines += ["", "## Validation errors", ""]
        lines.extend(f"- {message}" for message in validation["errors"])
    if validation["warnings"]:
        lines += ["", "## Validation warnings", ""]
        lines.extend(f"- {message}" for message in validation["warnings"])
    return "\n".join(lines) + "\n"


def _selftest_provenance() -> dict[str, Any]:
    clean = {"dirty": False, "status_porcelain": [], "commit": "0" * 40}
    return {
        "world_size": 1,
        "cuda_visible_devices": "0,1,2,3",
        "environment": {
            **FROZEN_ENVIRONMENT,
            "SGLANG_GLM52_OPT_HIT_FILE": "/tmp/glm52_opt_hits.json",
        },
        "repositories": {"kernel_harness": dict(clean), "sglang": dict(clean)},
        "candidate_file": {
            "path": "/tmp/moe_w2_direct_launch.py",
            "sha256": DIRECT_CANDIDATE_SHA256,
        },
        "candidate_metadata": None,
        "resolved_moe_runtime_flags": dict(FROZEN_MOE_FLAGS),
        "deep_gemm_pdl": {
            "applicable": True,
            "requested": True,
            "applied_before_input_setup_and_timing": True,
        },
    }


def _selftest_schema3(candidate: bool) -> dict[str, Any]:
    reference = [1.0 + index * 0.1 for index in range(10)]
    candidate_samples = [value * 0.9 for value in reference]
    ratios = [a / b for a, b in zip(reference, candidate_samples)]
    provenance = _selftest_provenance()
    if not candidate:
        provenance["candidate_file"] = None
    return {
        "schema_version": 3,
        "workload": {
            "name": "moe_w2_grouped_decode_m16_current_source_m5",
            "family": "moe_grouped_masked",
            "world_size": 1,
            "evidence_scope": "single_gpu_current_sglang_w2_component",
        },
        "evidence_scope": "single_gpu_current_sglang_w2_component",
        "reference": _summary(reference),
        "execution_mode": "eager_cuda_event",
        "timing_contract": (
            "interleaved paired A/B; maximum CUDA-event latency across ranks"
            if candidate
            else "maximum CUDA-event latency across ranks"
        ),
        "correctness": {
            "reference_completed": True,
            "candidate_checked": candidate,
            "candidate_passed": True if candidate else None,
            "post_timing_fresh_inputs_checked": True if candidate else False,
        },
        "provenance": provenance,
        "measurement": {
            "warmup": 3,
            "repeat": 10,
            "rank_order": [0],
            "sample_order": (
                [
                    ["reference", "candidate"]
                    if index % 2 == 0
                    else ["candidate", "reference"]
                    for index in range(10)
                ]
                if candidate
                else [["reference"] for _ in range(10)]
            ),
            "reference": {
                "local_samples_ms_by_rank": [reference],
                "rank_max_samples_ms": reference,
            },
            "candidate": (
                {
                    "local_samples_ms_by_rank": [candidate_samples],
                    "rank_max_samples_ms": candidate_samples,
                }
                if candidate
                else None
            ),
        },
        "candidate": (
            {
                **_summary(candidate_samples),
                "path": "/tmp/moe_w2_direct_launch.py",
                "sha256": DIRECT_CANDIDATE_SHA256,
                "speedup": statistics.median(ratios),
                "passes_3pct_median_gate": True,
                "paired_p10_speedup": _percentile_by_runner_contract(ratios, 0.1),
                "paired_p90_speedup": _percentile_by_runner_contract(ratios, 0.9),
            }
            if candidate
            else None
        ),
    }


def run_selftest() -> None:
    with tempfile.TemporaryDirectory(prefix="goal06-summary-selftest-") as temporary:
        root = Path(temporary)
        (root / "commands").mkdir()
        (root / "logs").mkdir()
        command = root / "commands" / "command.txt"
        command.write_text("python runner.py --output /tmp/result.json\n")
        log = root / "logs" / "log.txt"
        log.write_text("pass\n")
        baseline_row = ManifestRow(
            "source_exact_x_trial1",
            "baseline",
            "single_gpu_current_sglang_shape",
            "single_gpu_current_sglang_w2_component",
            "PASS",
            "0",
            log,
            command,
        )
        issues = Issues()
        baseline_data = _selftest_schema3(False)
        baseline_data["provenance"]["environment"]["SGLANG_GLM52_OPT_HIT_FILE"] = str(
            root / "glm52_opt_hits.json"
        )
        baseline = _validate_schema3(baseline_data, baseline_row, issues)
        assert baseline is not None and not issues.errors, issues.errors

        candidate_row = ManifestRow(
            "direct_x_trial1",
            "paired_attempt",
            "single_gpu_current_sglang_shape",
            "diagnostic_direct_launch_current_sglang_not_overlap_safe",
            "PASS",
            "0",
            log,
            command,
        )
        issues = Issues()
        candidate_data = _selftest_schema3(True)
        candidate_data["provenance"]["environment"]["SGLANG_GLM52_OPT_HIT_FILE"] = str(
            root / "glm52_opt_hits.json"
        )
        candidate = _validate_schema3(candidate_data, candidate_row, issues)
        assert candidate is not None and not issues.errors, issues.errors

        broken = _selftest_schema3(False)
        broken["provenance"]["environment"]["SGLANG_GLM52_OPT_HIT_FILE"] = str(
            root / "glm52_opt_hits.json"
        )
        broken["reference"]["median_ms"] = 99.0
        issues = Issues()
        _validate_schema3(broken, baseline_row, issues)
        assert any("raw-sample value" in error for error in issues.errors)

        graph_row = ManifestRow(
            "graph_moe_w2_handoff_decode_m16_current_source_m5",
            "graph_replay",
            "single_gpu_current_sglang_shape",
            "single_gpu_current_sglang_graph_component_not_deepep",
            "PASS",
            "0",
            log,
            command,
        )
        graph_report = {
            "schema_version": 2,
            "status": "pass",
            "scope": "single_gpu_graph_component_not_deepep_or_ep8_acceptance",
            "workload": {
                "name": "moe_w2_handoff_decode_m16_current_source_m5",
                "world_size": 1,
                "evidence_scope": "single_gpu_current_sglang_handoff_component",
            },
            "workload_evidence_scope": "single_gpu_current_sglang_handoff_component",
            "replays_requested": 5,
            "replays": [
                {
                    "index": index,
                    "input_variant": index % 2,
                    "correctness": "pass",
                    "output_poisoned_before_replay": True,
                    "fresh_stock_eager_oracle": True,
                    "repeated_eager_variant_checked": index >= 2,
                    "repeated_eager_variant_allclose": True if index >= 2 else None,
                }
                for index in range(5)
            ],
            "input_liveness": "pass_distinct_variants_produced_distinct_outputs",
            "comparison_tolerances": {"rtol": 0.02, "atol": 0.02},
            "candidate_graph_checked": False,
            "candidate_requested": None,
            "provenance": _selftest_provenance(),
        }
        graph_report["provenance"]["candidate_file"] = None
        graph_report["provenance"]["environment"]["SGLANG_GLM52_OPT_HIT_FILE"] = str(
            root / "glm52_opt_hits.json"
        )
        issues = Issues()
        graph = _validate_graph(graph_report, graph_row, issues)
        assert graph is not None and not issues.errors, issues.errors

        stats = root / "stats"
        stats.mkdir()
        csv_paths = {
            name: stats / f"sample_{name}.csv" for name in NSYS_REPORTS
        }
        csv_paths["nvtx_pushpop_trace"].write_text(
            "Start,End,Duration,Name,PID,TID\n"
            "100,300,200,:serving_native.measure.test.reference.sample0,42,7\n"
        )
        csv_paths["nvtx_gpu_proj_trace"].write_text(
            "Name,Projected Start (ns),Projected Duration (ns),PID,TID\n"
            ":serving_native.measure.test.reference.sample0,100,200,42,7\n"
            ":glm52_opt/moe_masked/moe_down_proj/decode/m16,120,100,42,7\n"
        )
        csv_paths["cuda_api_trace"].write_text(
            "Start,Duration,Name,Result,CorrID,Pid,Tid\n"
            "110,5,cudaMallocAsync,0,1,42,7\n"
            "120,4,cudaLaunchKernel,0,2,42,7\n"
        )
        csv_paths["cuda_kern_exec_trace"].write_text(
            "API Start,API Dur,Queue Start,Queue Dur,Kernel Start,Kernel Dur,Total Dur,PID,TID,API Function,Kernel Name\n"
            "120,4,124,6,130,20,30,42,7,cudaLaunchKernel,test_kernel\n"
        )
        issues = Issues()
        correlation = _correlate_profile_windows("sample", csv_paths, issues)
        assert not issues.errors, issues.errors
        assert correlation["sample_count"] == 1
        assert correlation["samples"][0]["allocation_api_counts"] == {
            "cudaMallocAsync": 1
        }
        assert correlation["samples"][0]["ordered_kernel_sequence"] == [
            "test_kernel"
        ]
        nvtx = _reduce_nvtx(csv_paths["nvtx_gpu_proj_trace"], issues)
        assert nvtx["range_names"] == [
            "serving_native.measure.test.reference.sample0"
        ]
        assert nvtx["registry_range_names"] == [
            "glm52_opt/moe_masked/moe_down_proj/decode/m16"
        ]

        inventory = _expected_inventory()
        assert len(inventory["labels"]) == 215
        assert len(inventory["artifact_contracts"]) == 176
        assert inventory["artifact_contracts"][
            "registry_moe_w2_handoff_decode_m16_current_source_m5_trial1"
        ] == {
            "schema": "runner",
            "workload": "moe_w2_handoff_decode_m16_current_source_m5",
            "phase": "paired_integration",
            "arm": "registry_integration",
            "json_file": "registry_moe_w2_handoff_decode_m16_current_source_m5_trial1.json",
        }
        assert inventory["artifact_contracts"][
            "source_exact_moe_w2_grouped_decode_m32_current_source_m9_trial3"
        ]["json_file"] == "moe_w2_grouped_decode_m32_current_source_m9_trial3.json"
        assert _classify_scope(
            {
                "world_size": 4,
                "evidence_scope": "diagnostic_ep4_lower_level_eager_no_overlap",
            },
            "selftest",
            Issues(),
        ) == "ep4_diagnostic_not_production"
    print("goal06 campaign summarizer selftest: PASS")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", nargs="?")
    parser.add_argument("--output-json")
    parser.add_argument("--output-md")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.selftest:
        run_selftest()
        return 0
    if args.campaign_dir is None:
        _parser().error("campaign_dir is required unless --selftest is used")
    campaign_dir = Path(args.campaign_dir).expanduser().resolve()
    report, issues = summarize(campaign_dir)
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else campaign_dir / "campaign_summary.json"
    )
    output_md = (
        Path(args.output_md).expanduser().resolve()
        if args.output_md
        else campaign_dir / "campaign_summary.md"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    output_md.write_text(render_markdown(report))
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "status": report["validation"]["status"],
                "errors": len(issues.errors),
                "warnings": len(issues.warnings),
                "output_json": str(output_json),
                "output_md": str(output_md),
                "disposition": "stock_fallback_required",
            },
            sort_keys=True,
        )
    )
    return 2 if args.strict and issues.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
