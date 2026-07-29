#!/usr/bin/env python3
"""Run the four bounded Task-07 one-SM tiles in isolated CUDA processes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _child(m: int, tile_n: int) -> int:
    import deep_gemm
    import torch

    from serving_native.candidates.task07_deep_gemm import (
        load_task07_deep_gemm,
    )
    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    runtime = Runtime(get_workload(f"shared_down_leaf_decode_m{m}"))
    try:
        inputs = runtime.build_inputs()
        packed_a = (inputs["x_fp8"], inputs["x_scale"])
        packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
        reference = torch.empty(
            (m, 6144), device="cuda", dtype=torch.bfloat16
        )
        candidate = torch.empty_like(reference)
        candidate.fill_(float("nan"))
        pointer = candidate.data_ptr()
        deep_gemm.fp8_gemm_nt(
            packed_a,
            packed_b,
            reference,
            compiled_dims="",
        )
        load_task07_deep_gemm().fp8_gemm_nt_task07_one_sm(
            packed_a,
            packed_b,
            candidate,
            tile_n,
        )
        torch.cuda.synchronize()
        absolute = (reference.float() - candidate.float()).abs()
        print(
            json.dumps(
                {
                    "m": m,
                    "tile_n": tile_n,
                    "logical_tile": f"{tile_n}x{m}x128",
                    "cluster": [1, 1, 1],
                    "bitwise": bool(torch.equal(reference, candidate)),
                    "mismatch_elements": int(
                        torch.count_nonzero(reference != candidate).item()
                    ),
                    "max_abs": float(absolute.max().item()),
                    "mean_abs": float(absolute.mean().item()),
                    "poison_cleared": bool(
                        torch.isfinite(candidate).all().item()
                    ),
                    "pointer_stable": pointer == candidate.data_ptr(),
                    "output": {
                        "dtype": str(candidate.dtype),
                        "shape": list(candidate.shape),
                        "stride": list(candidate.stride()),
                        "storage_offset": candidate.storage_offset(),
                    },
                    "packed_abi": {
                        "activation_dtype": str(inputs["x_fp8"].dtype),
                        "activation_scale_dtype": str(
                            inputs["x_scale"].dtype
                        ),
                        "activation_scale_shape": list(
                            inputs["x_scale"].shape
                        ),
                        "activation_scale_stride": list(
                            inputs["x_scale"].stride()
                        ),
                        "weight_dtype": str(inputs["weight_fp8"].dtype),
                        "weight_scale_dtype": str(
                            inputs["weight_scale"].dtype
                        ),
                        "weight_scale_shape": list(
                            inputs["weight_scale"].shape
                        ),
                        "weight_scale_stride": list(
                            inputs["weight_scale"].stride()
                        ),
                    },
                },
                sort_keys=True,
            )
        )
        return 0
    finally:
        runtime.close()


def _parent(output: Path) -> int:
    import torch

    from serving_native.candidates.task07_deep_gemm import SOURCE_ARTIFACTS
    from serving_native.contract_v2 import (
        collect_hardware_provenance,
        file_artifact,
        git_repository,
        utc_now,
    )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible not in {"2", "3"}:
        raise RuntimeError(
            "Task 07 feasibility must run under with_flexible_gpu.sh on "
            "physical GPU 2 or 3"
        )
    cache = os.environ.get("DG_JIT_CACHE_DIR", "")
    if "/07_dense_down_decode/" not in cache:
        raise RuntimeError("Task 07 task-local DeepGEMM cache is required")
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")

    rows: list[dict[str, Any]] = []
    for m in (16, 32):
        for tile_n in (128, 256):
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--child",
                str(m),
                str(tile_n),
            ]
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            stdout_lines = [
                line for line in completed.stdout.splitlines() if line.strip()
            ]
            payload = None
            if completed.returncode == 0 and stdout_lines:
                payload = json.loads(stdout_lines[-1])
            exact = bool(
                payload
                and payload["bitwise"]
                and payload["poison_cleared"]
                and payload["pointer_stable"]
            )
            illegal_address = "illegal memory access" in completed.stderr
            rows.append(
                {
                    "m": m,
                    "tile_n": tile_n,
                    "logical_tile": f"{tile_n}x{m}x128",
                    "cluster": [1, 1, 1],
                    "command": command,
                    "returncode": completed.returncode,
                    "stdout": completed.stdout,
                    "stderr": completed.stderr,
                    "result": payload,
                    "exact_correctness_passed": exact,
                    "illegal_memory_access": illegal_address,
                    "decision": (
                        "advance-to-performance"
                        if exact
                        else "reject-before-performance"
                    ),
                }
            )

    advancing = [
        row["logical_tile"]
        for row in rows
        if row["exact_correctness_passed"]
    ]
    rejected = [
        row["logical_tile"]
        for row in rows
        if not row["exact_correctness_passed"]
    ]
    expected_advancing = {"128x16x128", "128x32x128"}
    document = {
        "schema": "glm52_task07_bounded_feasibility_v1",
        "created_utc": utc_now(),
        "task": 7,
        "physical_gpu": int(visible),
        "hardware": collect_hardware_provenance(
            torch, torch.device("cuda", 0)
        ),
        "cache_paths": {
            name: os.environ.get(name)
            for name in (
                "DG_JIT_CACHE_DIR",
                "SGLANG_DG_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCH_EXTENSIONS_DIR",
                "CUDA_CACHE_PATH",
                "XDG_CACHE_HOME",
            )
        },
        "repositories": {
            "kernel_harness": git_repository(REPO_ROOT),
            "sglang": git_repository(SGLANG_ROOT),
        },
        "artifacts": [
            file_artifact(f"task07_source_{index:02d}", path)
            for index, path in enumerate(SOURCE_ARTIFACTS)
        ],
        "portfolio": rows,
        "advancing_tiles": advancing,
        "rejected_tiles": rejected,
        "all_four_tiles_executed": len(rows) == 4,
        "expected_outcome_reproduced": (
            set(advancing) == expected_advancing
            and all(
                row["illegal_memory_access"]
                for row in rows
                if row["tile_n"] == 256
            )
        ),
        "production_default": "off",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "advancing_tiles": advancing,
                "rejected_tiles": rejected,
                "expected_outcome_reproduced": document[
                    "expected_outcome_reproduced"
                ],
            },
            sort_keys=True,
        )
    )
    return 0 if document["expected_outcome_reproduced"] else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", nargs=2, metavar=("M", "TILE_N"), type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.child is None) == (args.output is None):
        parser.error("choose exactly one of --child or --output")
    return args


def main() -> int:
    args = parse_args()
    if args.child is not None:
        return _child(*args.child)
    return _parent(args.output.expanduser().resolve())


if __name__ == "__main__":
    raise SystemExit(main())
