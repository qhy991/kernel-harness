#!/usr/bin/env python3
"""Validate and render the independent EP4 normal-DeepEP identity lane."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
SGLANG_ROOT = (REPO_ROOT.parent / "sglang").resolve()
REFERENCE = (REPO_ROOT / "serving_native/candidates/reference.py").resolve()
OVERLAY = SGLANG_ROOT / "build/deepep-overlay-goal09"
WORKLOADS = (
    "ep4_deepep_normal_dispatch_prefill",
    "ep4_deepep_normal_combine_prefill",
)
TRIALS = (1, 2, 3)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from serving_native.workloads import as_dict, get_workload  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: Any, expected: float, field: str) -> None:
    require(
        isinstance(actual, (float, int))
        and not isinstance(actual, bool)
        and math.isfinite(float(actual))
        and math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12),
        f"{field} does not match samples",
    )


def validate_samples(value: Any, field: str) -> list[float]:
    require(isinstance(value, list) and len(value) == 10, f"{field} needs 10 samples")
    result = []
    for item in value:
        require(
            isinstance(item, (float, int))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            and float(item) > 0,
            f"{field} contains an invalid sample",
        )
        result.append(float(item))
    return result


def validate_summary(summary: dict[str, Any], samples: list[float], field: str) -> None:
    ordered = sorted(samples)
    expected = {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": ordered[8],
    }
    for name, value in expected.items():
        close(summary.get(name), value, f"{field}.{name}")


def validate_gpu_identity(evidence: Path) -> tuple[str, str]:
    gpu_path = evidence / "ep4_gpu_identity.txt"
    import_path = evidence / "ep4_deepep_import_identity.txt"
    require(gpu_path.is_file(), "missing EP4 GPU identity")
    require(import_path.is_file(), "missing DeepEP import identity")
    rows = list(csv.reader(gpu_path.read_text().splitlines(), skipinitialspace=True))
    require(len(rows) == 4, "EP4 capture must contain exactly four GPUs")
    indices: set[int] = set()
    uuids: set[str] = set()
    for row in rows:
        require(len(row) == 6, "GPU capture row needs six fields")
        fields = [field.strip() for field in row]
        require(fields[0].isdigit(), "invalid GPU index")
        index = int(fields[0])
        require(index in {0, 1, 2, 3} and index not in indices, "GPU index drift")
        indices.add(index)
        require(
            re.fullmatch(r"GPU-[0-9A-Fa-f-]+", fields[1]) is not None
            and fields[1] not in uuids,
            "GPU UUID drift",
        )
        uuids.add(fields[1])
        require(fields[2] == "NVIDIA B200", "non-B200 EP4 device")
        require(re.fullmatch(r"[0-9]+(?: MHz)?", fields[3]) is not None, "bad SM clock")
        require(
            re.fullmatch(r"[0-9]+(?: MHz)?", fields[4]) is not None,
            "bad memory clock",
        )
        require(re.fullmatch(r"P[0-9]+", fields[5]) is not None, "bad pstate")
    require(indices == {0, 1, 2, 3}, "EP4 physical indices are incomplete")

    imports = [line.strip() for line in import_path.read_text().splitlines() if line.strip()]
    expected_import = (OVERLAY / "deep_ep/__init__.py").resolve()
    require(len(imports) == 1, "DeepEP import capture needs one path")
    require(Path(imports[0]).resolve() == expected_import, "DeepEP import drift")
    require(expected_import.is_file(), "DeepEP overlay is missing")
    return sha256(gpu_path), imports[0]


def validate_tensor(
    abi: dict[str, Any],
    name: str,
    shape: list[int] | None,
    dtype: str,
    *,
    dynamic_rows: bool = False,
) -> None:
    value = abi.get(name)
    require(isinstance(value, dict), f"missing input_abi.{name}")
    actual_shape = value.get("shape")
    if dynamic_rows:
        require(
            isinstance(actual_shape, list)
            and len(actual_shape) == 2
            and isinstance(actual_shape[0], int)
            and actual_shape[0] > 0
            and actual_shape[1] == 6144,
            f"input_abi.{name}.shape mismatch",
        )
        stride = [6144, 1]
    else:
        require(actual_shape == shape, f"input_abi.{name}.shape mismatch")
        assert shape is not None
        stride = [shape[1], 1]
    require(value.get("stride") == stride, f"input_abi.{name}.stride mismatch")
    require(value.get("dtype") == dtype, f"input_abi.{name}.dtype mismatch")
    require(value.get("device") == "cuda:0", f"input_abi.{name}.device mismatch")
    require(value.get("is_contiguous") is True, f"input_abi.{name} not contiguous")


def validate_result(data: dict[str, Any], workload_name: str) -> None:
    require(data.get("schema_version") == 1, "schema version mismatch")
    workload = as_dict(get_workload(workload_name))
    require(data.get("workload") == workload, f"{workload_name}: workload mismatch")
    require(workload["world_size"] == 4, f"{workload_name}: not EP4")
    require(
        data.get("reference_policy") == "SGLANG_GLM52_OPT=0 production path",
        "reference policy mismatch",
    )
    require(
        data.get("correctness")
        == {
            "status": "passed",
            "comparison_scope": "complete observed result",
            "checked_before_timing": True,
        },
        "correctness contract mismatch",
    )
    require(data.get("execution_mode") == "eager_cuda_event", "execution mode mismatch")
    require(
        data.get("timing_contract")
        == "interleaved paired A/B; maximum CUDA-event latency across ranks",
        "timing contract mismatch",
    )
    runtime = data.get("runtime_config")
    require(isinstance(runtime, dict) and runtime.get("deep_gemm") is None, "runtime drift")
    require(
        isinstance(runtime.get("current_stream"), int),
        "current stream identity is invalid",
    )
    environment = data.get("environment")
    require(isinstance(environment, dict), "environment missing")
    require(environment.get("gpu_name") == "NVIDIA B200", "GPU mismatch")
    require(environment.get("compute_capability") == [10, 0], "CC mismatch")
    require(environment.get("multiprocessor_count") == 148, "SM count mismatch")
    require(
        Path(environment.get("sglang_root", "")).resolve() == SGLANG_ROOT,
        "SGLang root mismatch",
    )
    require(environment.get("deep_gemm_import") is None, "unexpected DeepGEMM import")

    abi = data.get("input_abi")
    require(isinstance(abi, dict), "input ABI missing")
    expected_keys = {"x_bf16", "topk_idx", "topk_weights"}
    if workload_name.endswith("combine_prefill"):
        expected_keys.add("combine_x")
    require(set(abi) == expected_keys, "input ABI keys mismatch")
    validate_tensor(abi, "x_bf16", [8192, 6144], "torch.bfloat16")
    validate_tensor(abi, "topk_idx", [8192, 8], "torch.int64")
    validate_tensor(abi, "topk_weights", [8192, 8], "torch.float32")
    if "combine_x" in expected_keys:
        validate_tensor(
            abi, "combine_x", None, "torch.bfloat16", dynamic_rows=True
        )

    reference = data.get("reference")
    candidate = data.get("candidate")
    require(isinstance(reference, dict), "reference result missing")
    require(isinstance(candidate, dict), "candidate result missing")
    ref_samples = validate_samples(reference.get("samples_ms"), "reference")
    cand_samples = validate_samples(candidate.get("samples_ms"), "candidate")
    validate_summary(reference, ref_samples, "reference")
    validate_summary(candidate, cand_samples, "candidate")
    ref_hash = sha256(REFERENCE)
    require(candidate.get("path") == str(REFERENCE), "candidate path mismatch")
    require(candidate.get("sha256") == ref_hash, "candidate hash mismatch")
    require(
        candidate.get("source_sha256") == {str(REFERENCE): ref_hash},
        "candidate source manifest mismatch",
    )
    require(candidate.get("metadata") is None, "unexpected candidate metadata")
    require(candidate.get("preflight") is None, "unexpected preflight")
    ratios = [ref / cand for ref, cand in zip(ref_samples, cand_samples)]
    ordered = sorted(ratios)
    recorded = candidate.get("paired_speedups")
    require(isinstance(recorded, list) and len(recorded) == 10, "paired samples missing")
    for index, expected in enumerate(ratios):
        close(recorded[index], expected, f"paired_speedups[{index}]")
    median = statistics.median(ratios)
    close(candidate.get("speedup"), median, "speedup")
    require(
        candidate.get("passes_3pct_median_gate") is (median >= 1.03),
        "gate mismatch",
    )
    close(candidate.get("paired_p10_speedup"), ordered[1], "p10")
    close(candidate.get("paired_p90_speedup"), ordered[8], "p90")


def summarize(evidence: Path = HERE) -> list[str]:
    _, import_identity = validate_gpu_identity(evidence)
    log_path = evidence / "ep4_campaign.log"
    require(log_path.is_file(), "EP4 campaign log missing")
    log = log_path.read_text()
    require(import_identity in log, "DeepEP identity absent from campaign log")
    rows = []
    digests: set[str] = set()
    cursor = log.find(import_identity)
    for workload in WORKLOADS:
        for trial in TRIALS:
            path = evidence / "ep4" / f"{workload}_identity_pair_{trial}.json"
            require(path.is_file(), f"missing EP4 result {path.name}")
            raw = path.read_text()
            data = json.loads(raw)
            canonical = json.dumps(data, indent=2, sort_keys=True) + "\n"
            require(raw == canonical, f"{path.name}: noncanonical JSON")
            digest = hashlib.sha256(raw.encode()).hexdigest()
            require(digest not in digests, f"{path.name}: copied result")
            digests.add(digest)
            validate_result(data, workload)
            position = log.find(canonical.rstrip(), cursor)
            require(position >= 0, f"{path.name}: result absent/out of order in log")
            cursor = position + len(canonical.rstrip())
            rows.append(
                "| {workload} | EP4 diagnostic | {trial} | {ref:.6f} ms | "
                "{cand:.6f} ms | {speedup:.6f}x | [{name}](ep4/{name}) |".format(
                    workload=workload,
                    trial=trial,
                    ref=data["reference"]["median_ms"],
                    cand=data["candidate"]["median_ms"],
                    speedup=data["candidate"]["speedup"],
                    name=path.name,
                )
            )
    require(len(digests) == 6, "EP4 result set incomplete")
    return rows


def main() -> int:
    print("\n".join(summarize()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
