#!/usr/bin/env python3
"""Compile and correctness-check the exact Task-05 DeepGEMM leaf, without timing."""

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
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    candidate = args.candidate.expanduser().resolve()
    os.environ["TASK05_DEEPGEMM_MANIFEST"] = str(manifest)

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from serving_native.runner import (
        Runtime,
        _compare,
        _correctness_snapshot,
        _load_candidate,
        _prepare_candidate,
        _candidate_result,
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
        runtime.accounting.phase = "compile_probe_candidate"
        candidate_result = _correctness_snapshot(
            runtime,
            inputs,
            lambda: _candidate_result(module, inputs, runtime),
        )
        _compare(reference, candidate_result)

        x_fp8 = inputs["x_fp8"]
        x_scale = inputs["x_scale"]
        weight_fp8 = inputs["weight_fp8"]
        weight_scale = inputs["weight_scale"]
        observed = candidate_result.observed
        report = {
            "status": "PASS",
            "workload": runtime.workload.name,
            "deep_gemm_policy": {
                "stock_pdl": runtime.deep_gemm_pdl,
                "stock_num_sms": runtime.deep_gemm_num_sms,
                "candidate_pdl": bool(module._FORK.get_pdl()),
                "candidate_num_sms": int(module._FORK.get_num_sms()),
            },
            "abi": {
                "activation": {
                    "dtype": str(x_fp8.dtype),
                    "shape": list(x_fp8.shape),
                    "stride": list(x_fp8.stride()),
                },
                "activation_scale": {
                    "dtype": str(x_scale.dtype),
                    "shape": list(x_scale.shape),
                    "stride": list(x_scale.stride()),
                },
                "weight": {
                    "dtype": str(weight_fp8.dtype),
                    "shape": list(weight_fp8.shape),
                    "stride": list(weight_fp8.stride()),
                },
                "weight_scale": {
                    "dtype": str(weight_scale.dtype),
                    "shape": list(weight_scale.shape),
                    "stride": list(weight_scale.stride()),
                },
                "output": {
                    "dtype": str(observed.dtype),
                    "shape": list(observed.shape),
                    "stride": list(observed.stride()),
                },
            },
            "manifest": json.loads(manifest.read_text()),
            "accounting": runtime.accounting.render(module),
        }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
