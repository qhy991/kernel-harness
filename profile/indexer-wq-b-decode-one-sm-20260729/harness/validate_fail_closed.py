#!/usr/bin/env python3
"""Prove explicit Task-10 selection aborts before launch off its exact ABI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest.expanduser().resolve(strict=True)
    candidate_path = args.candidate.expanduser().resolve(strict=True)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    os.environ["TASK10_CUTLASS_MANIFEST"] = str(manifest_path)

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from serving_native.runner import Runtime, _load_candidate
    from serving_native.workloads import get_workload

    module = _load_candidate(str(candidate_path))
    assert module is not None
    m = int(manifest["bucket_m"])
    runtime = Runtime(
        get_workload(f"linear_indexer_wq_b_decode_m{m}")
    )
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        cases: dict[str, Callable[[], Any]] = {
            "wrong_workload_family": lambda: module.run(
                inputs,
                SimpleNamespace(
                    workload=SimpleNamespace(family="not_packed_fp8_gemm")
                ),
            ),
            "wrong_m": lambda: module.matmul(
                inputs["x_fp8"][:-1],
                inputs["weight_fp8"],
                inputs["x_scale"][:-1],
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "wrong_n": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"][:-1],
                inputs["x_scale"],
                inputs["weight_scale"][:-1],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "wrong_k": lambda: module.matmul(
                inputs["x_fp8"][:, :-128],
                inputs["weight_fp8"][:, :-128],
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "activation_bf16": lambda: module.matmul(
                inputs["x_fp8"].to(torch.bfloat16),
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "weight_bf16": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"].to(torch.bfloat16),
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "activation_scale_fp32": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"].float(),
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "activation_scale_wrong_stride": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"].contiguous(),
                inputs["weight_scale"],
                inputs["block_size"],
                torch.bfloat16,
            ),
            "weight_scale_wrong_stride": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"].contiguous(),
                inputs["block_size"],
                torch.bfloat16,
            ),
            "wrong_block_recipe": lambda: module.matmul(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                [64, 128],
                torch.bfloat16,
            ),
            "wrong_output_dtype": lambda: module.task10_cutlass_fp8_fp8_bf16_nt(
                inputs["x_fp8"],
                inputs["x_scale"],
                inputs["weight_fp8"],
                inputs["weight_scale"],
                torch.empty(
                    (m, 4096),
                    dtype=torch.float32,
                    device=runtime.device,
                ),
            ),
            "apply_input_scale_present": lambda: module.linear(
                torch.empty(
                    (m, 2048),
                    dtype=torch.bfloat16,
                    device=runtime.device,
                ),
                inputs["weight_fp8"],
                [128, 128],
                inputs["weight_scale"],
                input_scale=torch.ones(
                    (1,), dtype=torch.float32, device=runtime.device
                ),
            ),
            "apply_bias_present": lambda: module.linear(
                torch.empty(
                    (m, 2048),
                    dtype=torch.bfloat16,
                    device=runtime.device,
                ),
                inputs["weight_fp8"],
                [128, 128],
                inputs["weight_scale"],
                bias=torch.zeros(
                    (4096,), dtype=torch.bfloat16, device=runtime.device
                ),
            ),
        }

        records = {}
        for name, fn in cases.items():
            hits_before = module.extension_hits()
            try:
                fn()
            except Exception as exc:
                torch.cuda.synchronize(runtime.device)
                records[name] = {
                    "aborted": True,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "extension_hits_before": hits_before,
                    "extension_hits_after": module.extension_hits(),
                    "aborted_before_extension_launch": (
                        module.extension_hits() == hits_before
                    ),
                }
            else:
                records[name] = {
                    "aborted": False,
                    "extension_hits_before": hits_before,
                    "extension_hits_after": module.extension_hits(),
                    "aborted_before_extension_launch": False,
                }

        target_hits_before = module.extension_hits()
        output = module.run(inputs, runtime)
        torch.cuda.synchronize(runtime.device)
        target = {
            "succeeded": bool(
                output.dtype == torch.bfloat16
                and tuple(output.shape) == (m, 4096)
            ),
            "extension_hits_before": target_hits_before,
            "extension_hits_after": module.extension_hits(),
            "exactly_one_extension_launch": (
                module.extension_hits() == target_hits_before + 1
            ),
        }
        all_cases_fail_closed = all(
            row["aborted"] and row["aborted_before_extension_launch"]
            for row in records.values()
        )
        report = {
            "schema": "glm52-task10-fail-closed-v1",
            "status": (
                "PASS"
                if all_cases_fail_closed
                and target["succeeded"]
                and target["exactly_one_extension_launch"]
                else "FAIL"
            ),
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "candidate_path": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
            "bucket_m": m,
            "declared_fallback": module.DECLARED_FALLBACK,
            "unsupported_cases": records,
            "target_control": target,
            "policy": {
                "explicit_candidate_errors_propagate": True,
                "stock_after_candidate_error": 0,
                "production_dispatch_added": False,
                "prefix_layer_phase_fp4_and_topology_misses": (
                    "remain stock because no Task-10 production integration "
                    "or registry entry is installed"
                ),
            },
        }
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "PASS" else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
