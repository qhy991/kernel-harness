#!/usr/bin/env python3
"""Correctness/topology probe for one Task-05 CUTLASS packed-scale binary."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    candidate = args.candidate.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["TASK05_CUTLASS_MANIFEST"] = str(manifest)

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from serving_native.runner import (
        Runtime,
        _candidate_result,
        _compare,
        _correctness_snapshot,
        _load_candidate,
        _prepare_candidate,
    )
    from serving_native.workloads import get_workload

    module = _load_candidate(str(candidate))
    assert module is not None
    runtime = Runtime(get_workload("linear_attn_o_prefill_m4096"))
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs

        runtime.accounting.phase = "compile_probe_stock"
        reference = _correctness_snapshot(
            runtime,
            inputs,
            lambda: runtime.reference(inputs),
        )
        runtime.accounting.phase = "compile_probe_prepare"
        _prepare_candidate(module, inputs, runtime)
        launch_metadata = module.inspect(inputs)
        runtime.accounting.phase = "compile_probe_candidate"
        candidate_result = _correctness_snapshot(
            runtime,
            inputs,
            lambda: _candidate_result(module, inputs, runtime),
        )
        _compare(reference, candidate_result)

        observed = candidate_result.observed
        report = {
            "status": "PASS",
            "workload": runtime.workload.name,
            "manifest": json.loads(manifest.read_text()),
            "launch_metadata_fields": [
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
                "transpose_equivalent",
            ],
            "launch_metadata": launch_metadata,
            "deep_gemm_stock_policy": {
                "pdl": runtime.deep_gemm_pdl,
                "num_sms": runtime.deep_gemm_num_sms,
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
                    "dtype": str(observed.dtype),
                    "shape": list(observed.shape),
                    "stride": list(observed.stride()),
                },
            },
            "accounting": runtime.accounting.render(module),
        }
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
