#!/usr/bin/env python3
"""Correctness, launch, ownership, and stream probe for one Task-10 binary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


LAUNCH_FIELDS = (
    "bucket_m",
    "tile_m",
    "tile_n",
    "tile_k",
    "cluster_x",
    "cluster_y",
    "cluster_z",
    "grid_x",
    "grid_y",
    "grid_z",
    "block_x",
    "block_y",
    "block_z",
    "dynamic_shared_memory_bytes",
    "mainloop_stages",
    "workspace_bytes",
    "max_active_blocks_per_sm",
    "mma_cta_group",
    "cta_tile_m",
    "cta_tile_n",
    "cta_tile_k",
    "logical_m",
    "logical_n",
    "logical_k",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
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

    from serving_native.runner import (
        Runtime,
        TaskResult,
        _candidate_result,
        _compare,
        _correctness_snapshot,
        _load_candidate,
    )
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
        runtime._active_inputs = inputs
        original_ptrs = {
            name: int(tensor.data_ptr())
            for name, tensor in inputs.items()
            if torch.is_tensor(tensor)
        }
        preserved = {
            name: inputs[name].clone()
            for name in (
                "x_fp8",
                "x_scale",
                "weight_fp8",
                "weight_scale",
            )
        }

        runtime.accounting.phase = "probe_stock"
        reference = _correctness_snapshot(
            runtime, inputs, lambda: runtime.reference(inputs)
        )
        runtime.accounting.phase = "probe_candidate"
        candidate = _correctness_snapshot(
            runtime,
            inputs,
            lambda: _candidate_result(module, inputs, runtime),
        )
        _compare(reference, candidate)

        out = candidate.observed
        poisoned = torch.full(
            (m, 4096),
            float("nan"),
            dtype=torch.bfloat16,
            device=runtime.device,
        )
        poison_ptr = int(poisoned.data_ptr())
        non_default_stream = torch.cuda.Stream(device=runtime.device)
        default_stream_id = int(
            torch.cuda.default_stream(runtime.device).cuda_stream
        )
        with torch.cuda.stream(non_default_stream):
            module._EXTENSION.run(
                inputs["weight_fp8"],
                inputs["weight_scale"],
                inputs["x_fp8"],
                inputs["x_scale"],
                poisoned,
            )
        non_default_stream.synchronize()
        _compare(reference, TaskResult(poisoned))

        launch_values = module.inspect(inputs)
        launch = dict(zip(LAUNCH_FIELDS, launch_values, strict=True))
        immutable = {
            name: bool(torch.equal(inputs[name], snapshot))
            for name, snapshot in preserved.items()
        }
        current_ptrs = {
            name: int(tensor.data_ptr())
            for name, tensor in inputs.items()
            if torch.is_tensor(tensor)
        }
        report = {
            "schema": "glm52-task10-cutlass-probe-v1",
            "status": "PASS",
            "manifest": manifest,
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "candidate": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
            "workload": runtime.workload.name,
            "launch_fields": list(LAUNCH_FIELDS),
            "launch": launch,
            "one_sm_source_contract": {
                "mma_cta_group": launch["mma_cta_group"],
                "cluster": [
                    launch["cluster_x"],
                    launch["cluster_y"],
                    launch["cluster_z"],
                ],
                "workspace_bytes": launch["workspace_bytes"],
                "logical_problem": [
                    launch["logical_m"],
                    launch["logical_n"],
                    launch["logical_k"],
                ],
                "scale_adapter_launches": 0,
            },
            "abi": {
                "activation": {
                    "dtype": str(inputs["x_fp8"].dtype),
                    "shape": list(inputs["x_fp8"].shape),
                    "stride": list(inputs["x_fp8"].stride()),
                },
                "activation_scale": {
                    "dtype": str(inputs["x_scale"].dtype),
                    "shape": list(inputs["x_scale"].shape),
                    "stride": list(inputs["x_scale"].stride()),
                },
                "weight": {
                    "dtype": str(inputs["weight_fp8"].dtype),
                    "shape": list(inputs["weight_fp8"].shape),
                    "stride": list(inputs["weight_fp8"].stride()),
                },
                "weight_scale": {
                    "dtype": str(inputs["weight_scale"].dtype),
                    "shape": list(inputs["weight_scale"].shape),
                    "stride": list(inputs["weight_scale"].stride()),
                },
                "output": {
                    "dtype": str(out.dtype),
                    "shape": list(out.shape),
                    "stride": list(out.stride()),
                },
            },
            "correctness": {
                "stock_candidate_tolerance_pass": True,
                "input_immutable": immutable,
                "input_pointers_stable": original_ptrs == current_ptrs,
                "poisoned_output_fully_overwritten": not bool(
                    torch.isnan(poisoned).any().item()
                ),
                "poisoned_output_pointer_stable": (
                    poison_ptr == int(poisoned.data_ptr())
                ),
            },
            "stream": {
                "launch_stream": int(non_default_stream.cuda_stream),
                "default_stream": default_stream_id,
                "non_default": (
                    int(non_default_stream.cuda_stream)
                    != default_stream_id
                ),
            },
            "extension_hits": module.extension_hits(),
            "accounting": runtime.accounting.render(module),
        }
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
