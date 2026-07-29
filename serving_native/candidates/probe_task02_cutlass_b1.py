#!/usr/bin/env python3
"""Fresh-input correctness probe for Task 02's two bounded CUTLASS B1 tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_stats(torch, reference, candidate):
    difference = (reference.float() - candidate.float()).abs()
    mismatch = reference.ne(candidate)
    return {
        "bitwise": bool(not mismatch.any().item()),
        "finite": bool(torch.isfinite(candidate).all().item()),
        "mismatch_elements": int(mismatch.sum().item()),
        "elements": int(reference.numel()),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from serving_native.candidates import (
        fused_qkv_a_prefill_cutlass_b1_128 as b1_128,
    )
    from serving_native.candidates import (
        fused_qkv_a_prefill_cutlass_b1_256 as b1_256,
    )
    from serving_native.runner import Runtime, TaskResult, _clone_result
    from serving_native.workloads import get_workload

    workload = get_workload("linear_fused_qkv_a_prefill_m4096")
    runtime = Runtime(workload, "eager")
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        runtime.prepare_inputs(inputs)
        reference = _clone_result(runtime.reference(inputs)).observed
        scale_snapshots = {
            name: value.clone()
            for name, value in inputs.items()
            if name in ("x_scale", "weight_scale")
        }

        variants = {}
        for name, module in (("b1_128", b1_128), ("b1_256", b1_256)):
            runtime.prepare_inputs(inputs)
            value = module.run(inputs, runtime)
            candidate = (
                value.observed if isinstance(value, TaskResult) else value
            )
            torch.cuda.synchronize(runtime.device)
            variants[name] = {
                **_tensor_stats(torch, reference, candidate),
                "identity": module.CANDIDATE_IDENTITY,
                "configuration": module.CANDIDATE_CONFIGURATION,
            }

        scales_immutable = all(
            torch.equal(inputs[name], before)
            for name, before in scale_snapshots.items()
        )
        document = {
            "schema": "task02_cutlass_b1_correctness_probe_v1",
            "workload": workload.name,
            "fresh_production_packed_inputs": True,
            "reference": "stock SGLang packed-UE8M0 DeepGEMM",
            "variants": variants,
            "scales_immutable": scales_immutable,
            "build": b1_128.BUILD_METADATA,
            "artifacts": {
                "probe": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256(Path(__file__).resolve()),
                },
                "candidate_128": {
                    "path": str(Path(b1_128.__file__).resolve()),
                    "sha256": _sha256(Path(b1_128.__file__).resolve()),
                },
                "candidate_256": {
                    "path": str(Path(b1_256.__file__).resolve()),
                    "sha256": _sha256(Path(b1_256.__file__).resolve()),
                },
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "b1_128": variants["b1_128"],
                    "b1_256": variants["b1_256"],
                    "scales_immutable": scales_immutable,
                },
                sort_keys=True,
            )
        )
        return 0 if all(
            item["bitwise"] and item["finite"]
            for item in variants.values()
        ) and scales_immutable else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
