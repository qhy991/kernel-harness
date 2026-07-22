#!/usr/bin/env python3
"""Validate and render the EP4-only DeepEP identity baselines.

The EP4 lane is diagnostic evidence, not the production EP8 acceptance lane.  This
validator deliberately pins the complete workload, candidate, runtime, and capture
identity so a copied or relabelled result cannot be rendered as fresh EP4 evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SGLANG_ROOT = REPO_ROOT.parent / "sglang"
REFERENCE_CANDIDATE = REPO_ROOT / "serving_native" / "candidates" / "reference.py"
DEEPEP_OVERLAY = SGLANG_ROOT / "build" / "deepep-overlay-goal08"
WORKLOADS = (
    "ep4_deepep_normal_dispatch_prefill",
    "ep4_deepep_normal_combine_prefill",
)
TRIALS = (1, 2, 3)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.workloads import as_dict, get_workload  # noqa: E402


@dataclass(frozen=True)
class CampaignIdentity:
    gpu_count: int
    gpu_capture_sha256: str
    log: str
    results_start: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _close(actual: Any, expected: float, field: str) -> None:
    _require(
        isinstance(actual, (float, int))
        and not isinstance(actual, bool)
        and math.isfinite(float(actual))
        and math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12),
        f"{field} does not match samples: got {actual!r}, expected {expected!r}",
    )


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": ordered[p95_index],
    }


def _validate_samples(value: Any, field: str) -> list[float]:
    _require(isinstance(value, list) and len(value) == 10, f"{field} must have 10 samples")
    samples: list[float] = []
    for index, sample in enumerate(value):
        _require(
            isinstance(sample, (float, int))
            and not isinstance(sample, bool)
            and math.isfinite(float(sample))
            and float(sample) > 0.0,
            f"{field}[{index}] must be a finite positive number",
        )
        samples.append(float(sample))
    return samples


def _validate_tensor(
    abi: dict[str, Any],
    name: str,
    *,
    shape: list[int] | None = None,
    dynamic_rows: bool = False,
    dtype: str,
) -> None:
    _require(name in abi and isinstance(abi[name], dict), f"input_abi.{name} is missing")
    value = abi[name]
    expected_keys = {"shape", "stride", "dtype", "device", "is_contiguous"}
    _require(set(value) == expected_keys, f"input_abi.{name} has unexpected fields")
    if dynamic_rows:
        actual_shape = value["shape"]
        _require(
            isinstance(actual_shape, list)
            and len(actual_shape) == 2
            and isinstance(actual_shape[0], int)
            and not isinstance(actual_shape[0], bool)
            and actual_shape[0] > 0
            and actual_shape[1] == 6144,
            f"input_abi.{name}.shape is not [positive_rows, 6144]",
        )
        expected_stride = [6144, 1]
    else:
        _require(value["shape"] == shape, f"input_abi.{name}.shape mismatch")
        expected_stride = [shape[1], 1] if shape is not None else None
    _require(value["stride"] == expected_stride, f"input_abi.{name}.stride mismatch")
    _require(value["dtype"] == dtype, f"input_abi.{name}.dtype mismatch")
    _require(value["device"] == "cuda:0", f"input_abi.{name}.device mismatch")
    _require(value["is_contiguous"] is True, f"input_abi.{name} is not contiguous")


def _validate_input_abi(workload: str, value: Any) -> None:
    _require(isinstance(value, dict), "input_abi must be an object")
    expected_keys = {"x_bf16", "topk_idx", "topk_weights"}
    if workload == "ep4_deepep_normal_combine_prefill":
        expected_keys.add("combine_x")
    _require(set(value) == expected_keys, f"{workload}: input_abi keys mismatch")
    _validate_tensor(value, "x_bf16", shape=[8192, 6144], dtype="torch.bfloat16")
    _validate_tensor(value, "topk_idx", shape=[8192, 8], dtype="torch.int64")
    _validate_tensor(value, "topk_weights", shape=[8192, 8], dtype="torch.float32")
    if "combine_x" in expected_keys:
        _validate_tensor(value, "combine_x", dynamic_rows=True, dtype="torch.bfloat16")


def _parse_clock(value: str, field: str) -> int:
    match = re.fullmatch(r"([0-9]+)(?:\s+MHz)?", value.strip())
    _require(match is not None, f"invalid {field} in GPU capture: {value!r}")
    clock = int(match.group(1))
    _require(clock > 0, f"non-positive {field} in GPU capture")
    return clock


def _load_campaign_identity(
    evidence_dir: Path,
    deepep_overlay: Path,
) -> CampaignIdentity:
    gpu_path = evidence_dir / "ep4_gpu_identity.txt"
    import_path = evidence_dir / "ep4_deepep_import_identity.txt"
    log_path = evidence_dir / "ep4_campaign.log"
    _require(gpu_path.is_file(), f"missing GPU identity capture: {gpu_path}")
    _require(import_path.is_file(), f"missing DeepEP import capture: {import_path}")
    _require(log_path.is_file(), f"missing EP4 campaign log: {log_path}")

    gpu_lines = [line for line in gpu_path.read_text().splitlines() if line.strip()]
    rows = list(csv.reader(gpu_lines, skipinitialspace=True))
    _require(len(rows) == 4, "EP4 GPU capture must contain exactly four GPUs")
    indices: set[int] = set()
    uuids: set[str] = set()
    for row_number, row in enumerate(rows, start=1):
        _require(len(row) == 6, f"GPU capture row {row_number} must contain six fields")
        fields = [field.strip() for field in row]
        try:
            index = int(fields[0])
        except ValueError as error:
            raise ValueError(f"invalid GPU index in capture row {row_number}") from error
        _require(index in (0, 1, 2, 3), f"unexpected GPU index {index}")
        _require(index not in indices, f"duplicate GPU index {index}")
        indices.add(index)
        _require(re.fullmatch(r"GPU-[0-9A-Fa-f-]+", fields[1]) is not None, "invalid GPU UUID")
        _require(fields[1] not in uuids, f"duplicate GPU UUID {fields[1]}")
        uuids.add(fields[1])
        _require(fields[2] == "NVIDIA B200", f"GPU {index} is not an NVIDIA B200")
        _parse_clock(fields[3], "SM clock")
        _parse_clock(fields[4], "memory clock")
        _require(re.fullmatch(r"P[0-9]+", fields[5]) is not None, "invalid GPU pstate")
    _require(indices == {0, 1, 2, 3}, "GPU capture must contain physical GPUs 0,1,2,3")

    import_lines = [line.strip() for line in import_path.read_text().splitlines() if line.strip()]
    _require(len(import_lines) == 1, "DeepEP import capture must contain exactly one path")
    expected_import = (deepep_overlay / "deep_ep" / "__init__.py").resolve()
    _require(expected_import.is_file(), f"expected DeepEP overlay import is missing: {expected_import}")
    _require(
        Path(import_lines[0]).resolve() == expected_import,
        f"DeepEP import identity mismatch: {import_lines[0]!r}",
    )

    log = log_path.read_text()
    cursor = log.find(import_lines[0])
    _require(cursor >= 0, "DeepEP import identity is absent from the campaign log")
    cursor += len(import_lines[0])
    for line in gpu_lines:
        position = log.find(line, cursor)
        _require(position >= 0, "GPU capture is absent or out of order in the campaign log")
        cursor = position + len(line)

    return CampaignIdentity(
        gpu_count=len(rows),
        gpu_capture_sha256=_sha256(gpu_path),
        log=log,
        results_start=cursor,
    )


def _validate_result(
    data: dict[str, Any],
    *,
    workload: str,
    gpu_count: int,
    candidate_path: Path,
    sglang_root: Path,
) -> None:
    _require(data.get("schema_version") == 1, f"{workload}: schema_version mismatch")
    expected_workload = as_dict(get_workload(workload))
    _require(data.get("workload") == expected_workload, f"{workload}: full workload mismatch")
    _require(
        data["workload"]["world_size"] == gpu_count == 4,
        f"{workload}: workload/GPU-count topology mismatch",
    )
    _require(
        data.get("reference_policy") == "SGLANG_GLM52_OPT=0 production path",
        f"{workload}: reference policy mismatch",
    )
    _require(
        data.get("correctness")
        == {
            "status": "passed",
            "comparison_scope": "complete observed result",
            "checked_before_timing": True,
        },
        f"{workload}: correctness contract mismatch",
    )
    _require(data.get("execution_mode") == "eager_cuda_event", f"{workload}: execution mode mismatch")
    _require(
        data.get("timing_contract")
        == "interleaved paired A/B; maximum CUDA-event latency across ranks",
        f"{workload}: timing contract mismatch",
    )

    runtime = data.get("runtime_config")
    _require(isinstance(runtime, dict) and set(runtime) == {"deep_gemm", "current_stream"}, f"{workload}: runtime_config mismatch")
    _require(runtime["deep_gemm"] is None, f"{workload}: unexpected DeepGEMM configuration")
    _require(
        isinstance(runtime["current_stream"], int)
        and not isinstance(runtime["current_stream"], bool)
        and runtime["current_stream"] >= 0,
        f"{workload}: invalid CUDA stream identity",
    )

    environment = data.get("environment")
    expected_environment_keys = {
        "torch",
        "torch_cuda",
        "gpu_name",
        "compute_capability",
        "multiprocessor_count",
        "total_memory_bytes",
        "sglang_root",
        "deep_gemm_import",
    }
    _require(
        isinstance(environment, dict) and set(environment) == expected_environment_keys,
        f"{workload}: environment fields mismatch",
    )
    _require(isinstance(environment["torch"], str) and environment["torch"], f"{workload}: missing torch version")
    _require(
        isinstance(environment["torch_cuda"], str) and environment["torch_cuda"],
        f"{workload}: missing torch CUDA version",
    )
    _require(environment["gpu_name"] == "NVIDIA B200", f"{workload}: GPU name mismatch")
    _require(environment["compute_capability"] == [10, 0], f"{workload}: compute capability mismatch")
    _require(environment["multiprocessor_count"] == 148, f"{workload}: SM count mismatch")
    _require(
        isinstance(environment["total_memory_bytes"], int)
        and not isinstance(environment["total_memory_bytes"], bool)
        and environment["total_memory_bytes"] > 0,
        f"{workload}: invalid GPU memory capacity",
    )
    _require(
        Path(environment["sglang_root"]).resolve() == sglang_root.resolve(),
        f"{workload}: SGLang worktree mismatch",
    )
    _require(environment["deep_gemm_import"] is None, f"{workload}: unexpected DeepGEMM import")
    _validate_input_abi(workload, data.get("input_abi"))

    reference = data.get("reference")
    candidate = data.get("candidate")
    _require(isinstance(reference, dict), f"{workload}: reference result missing")
    _require(isinstance(candidate, dict), f"{workload}: candidate result missing")
    reference_samples = _validate_samples(reference.get("samples_ms"), f"{workload}.reference.samples_ms")
    candidate_samples = _validate_samples(candidate.get("samples_ms"), f"{workload}.candidate.samples_ms")
    for key, expected in _summary(reference_samples).items():
        _close(reference.get(key), expected, f"{workload}.reference.{key}")
    for key, expected in _summary(candidate_samples).items():
        _close(candidate.get(key), expected, f"{workload}.candidate.{key}")

    resolved_candidate = candidate_path.resolve()
    candidate_sha = _sha256(resolved_candidate)
    _require(Path(candidate.get("path", "")).resolve() == resolved_candidate, f"{workload}: candidate path mismatch")
    _require(candidate.get("sha256") == candidate_sha, f"{workload}: candidate hash mismatch")
    _require(
        candidate.get("source_sha256") == {str(resolved_candidate): candidate_sha},
        f"{workload}: candidate source identity mismatch",
    )
    _require(candidate.get("metadata") is None, f"{workload}: unexpected candidate metadata")
    _require(candidate.get("preflight") is None, f"{workload}: unexpected candidate preflight")

    ratios = [ref_ms / cand_ms for ref_ms, cand_ms in zip(reference_samples, candidate_samples)]
    ordered_ratios = sorted(ratios)
    _require(len(candidate.get("paired_speedups", [])) == len(ratios), f"{workload}: paired speedups missing")
    for index, (actual, expected) in enumerate(zip(candidate["paired_speedups"], ratios)):
        _close(actual, expected, f"{workload}.candidate.paired_speedups[{index}]")
    speedup = statistics.median(ratios)
    _close(candidate.get("speedup"), speedup, f"{workload}.candidate.speedup")
    _require(
        candidate.get("passes_3pct_median_gate") is (speedup >= 1.03),
        f"{workload}: 3% gate value mismatch",
    )
    _close(
        candidate.get("paired_p10_speedup"),
        ordered_ratios[min(len(ordered_ratios) - 1, int(0.1 * len(ordered_ratios)))],
        f"{workload}.candidate.paired_p10_speedup",
    )
    _close(
        candidate.get("paired_p90_speedup"),
        ordered_ratios[min(len(ordered_ratios) - 1, max(0, int(0.9 * len(ordered_ratios)) - 1))],
        f"{workload}.candidate.paired_p90_speedup",
    )


def summarize(
    *,
    evidence_dir: Path = HERE,
    candidate_path: Path = REFERENCE_CANDIDATE,
    sglang_root: Path = SGLANG_ROOT,
    deepep_overlay: Path = DEEPEP_OVERLAY,
) -> list[str]:
    identity = _load_campaign_identity(evidence_dir, deepep_overlay)
    rows: list[str] = []
    result_hashes: set[str] = set()
    log_cursor = identity.results_start
    for workload in WORKLOADS:
        for trial in TRIALS:
            path = evidence_dir / "ep4" / f"{workload}_identity_pair_{trial}.json"
            _require(path.is_file(), f"missing EP4 result: {path}")
            raw = path.read_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid EP4 result JSON: {path}") from error
            _require(isinstance(data, dict), f"EP4 result must be an object: {path}")
            canonical = json.dumps(data, indent=2, sort_keys=True)
            _require(raw == canonical + "\n", f"result is not canonical runner output: {path}")
            digest = hashlib.sha256(raw.encode()).hexdigest()
            _require(digest not in result_hashes, f"duplicate/copy result detected: {path}")
            result_hashes.add(digest)

            _validate_result(
                data,
                workload=workload,
                gpu_count=identity.gpu_count,
                candidate_path=candidate_path,
                sglang_root=sglang_root,
            )
            log_position = identity.log.find(canonical, log_cursor)
            _require(
                log_position >= 0,
                f"{path.name}: exact result body is absent or out of order in campaign log",
            )
            _require(
                identity.log.find(canonical, log_position + len(canonical)) < 0,
                f"{path.name}: result body occurs more than once in campaign log",
            )
            log_cursor = log_position + len(canonical)

            reference = data["reference"]
            candidate = data["candidate"]
            rows.append(
                "| {workload} | EP4 diagnostic | {trial} | {ref:.6f} ms | "
                "{cand:.6f} ms | {speedup:.6f}x | [{name}](ep4/{name}) |".format(
                    workload=workload,
                    trial=trial,
                    ref=reference["median_ms"],
                    cand=candidate["median_ms"],
                    speedup=candidate["speedup"],
                    name=path.name,
                )
            )
    _require(len(result_hashes) == len(WORKLOADS) * len(TRIALS), "EP4 result set is incomplete")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, default=HERE)
    args = parser.parse_args()
    for row in summarize(evidence_dir=args.evidence_dir.resolve()):
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
