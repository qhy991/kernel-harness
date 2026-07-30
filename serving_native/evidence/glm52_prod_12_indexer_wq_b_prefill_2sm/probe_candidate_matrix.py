#!/usr/bin/env python3
"""Adversarial exact-ABI correctness matrix for all retained Task 12 leaves."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


CANDIDATES = {
    "a0_dynamic": (
        "serving_native.candidates."
        "indexer_wq_b_prefill_deepgemm_dynamic"
    ),
    "a1_nk": (
        "serving_native.candidates.indexer_wq_b_prefill_deepgemm_nk"
    ),
    "a1_mnk": (
        "serving_native.candidates.indexer_wq_b_prefill_deepgemm_mnk"
    ),
    "b1_direct128": (
        "serving_native.candidates."
        "indexer_wq_b_prefill_cutlass_direct128"
    ),
    "b1_direct256": (
        "serving_native.candidates."
        "indexer_wq_b_prefill_cutlass_direct256"
    ),
    "b1_swapab128": (
        "serving_native.candidates."
        "indexer_wq_b_prefill_cutlass_swapab128"
    ),
}


def tensor_sha256(tensor: Any) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def file_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(resolved),
        "size_bytes": resolved.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def clone_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    import torch

    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def input_snapshots(inputs: dict[str, Any]) -> dict[str, Any]:
    import torch

    return {
        key: value.clone()
        for key, value in inputs.items()
        if torch.is_tensor(value)
    }


def snapshots_equal(
    inputs: dict[str, Any], snapshots: dict[str, Any]
) -> bool:
    import torch

    return all(
        torch.equal(inputs[key], snapshot)
        for key, snapshot in snapshots.items()
    )


def make_cases(base: dict[str, Any]) -> dict[str, dict[str, Any]]:
    import torch

    cases: dict[str, dict[str, Any]] = {}

    cases["random"] = clone_inputs(base)

    zero = clone_inputs(base)
    zero["x_fp8"].zero_()
    cases["zero"] = zero

    ramp = clone_inputs(base)
    ramp_pattern = torch.linspace(
        -448.0,
        448.0,
        ramp["x_fp8"].shape[1],
        device=ramp["x_fp8"].device,
        dtype=torch.float32,
    ).to(ramp["x_fp8"].dtype)
    ramp["x_fp8"].copy_(ramp_pattern.unsqueeze(0))
    cases["ramp"] = ramp

    extreme = clone_inputs(base)
    extreme["x_fp8"].fill_(448.0)
    extreme["x_fp8"][:, 1::2].fill_(-448.0)
    cases["extreme_finite"] = extreme

    exponent = clone_inputs(base)
    values = torch.tensor(
        [
            -448.0,
            -240.0,
            -2.0**-6,
            -2.0**-9,
            0.0,
            2.0**-9,
            2.0**-6,
            240.0,
            448.0,
        ],
        dtype=torch.float32,
        device=exponent["x_fp8"].device,
    ).to(exponent["x_fp8"].dtype)
    repeats = (
        exponent["x_fp8"].shape[1] + values.numel() - 1
    ) // values.numel()
    pattern = values.repeat(repeats)[: exponent["x_fp8"].shape[1]]
    exponent["x_fp8"].copy_(pattern.unsqueeze(0))
    cases["fp8_exponent_boundaries"] = exponent

    groups = clone_inputs(base)
    for group in range(16):
        value = float(group + 1)
        if group % 2:
            value = -value
        groups["x_fp8"][:, group * 128 : (group + 1) * 128].fill_(
            value
        )
    groups["x_scale"].copy_(torch.roll(groups["x_scale"], 1, dims=1))
    # The synthetic random weight blocks quantize to one repeated UE8M0
    # exponent word.  Reuse the activation's independently valid packed
    # words so the weight-scale bytes genuinely change without inventing an
    # invalid encoding.
    groups["weight_scale"].copy_(
        torch.roll(base["x_scale"], 1, dims=1)
    )
    cases["all_k128_groups_and_packed_words"] = groups

    changed_weight = clone_inputs(base)
    changed_weight["weight_fp8"].view(torch.uint8).copy_(
        torch.roll(
            changed_weight["weight_fp8"].view(torch.uint8),
            1,
            dims=0,
        )
    )
    changed_weight["weight_scale"].copy_(
        torch.roll(base["x_scale"], 1, dims=0)
    )
    cases["changed_weight_and_scale"] = changed_weight

    return cases


def output_record(torch: Any, reference: Any, candidate: Any) -> dict[str, Any]:
    ref_f = reference.float()
    cand_f = candidate.float()
    diff = (ref_f - cand_f).abs()
    return {
        "shape_exact": candidate.shape == reference.shape,
        "dtype_exact": candidate.dtype == reference.dtype,
        "finite": bool(torch.isfinite(cand_f).all().item()),
        "allclose": bool(
            torch.allclose(
                ref_f,
                cand_f,
                rtol=2e-2,
                atol=2e-2,
                equal_nan=False,
            )
        ),
        "max_abs_diff": float(diff.max().item()),
        "first_output_tile_max_abs_diff": float(
            diff[:128, :128].max().item()
        ),
        "last_output_tile_max_abs_diff": float(
            diff[-128:, -128:].max().item()
        ),
        "candidate_sha256": tensor_sha256(candidate),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ["SGLANG_GLM52_OPT"] = "0"

    import torch

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    modules = {
        name: importlib.import_module(module)
        for name, module in CANDIDATES.items()
    }
    runtime = Runtime(get_workload("linear_indexer_wq_b_prefill_m4096"))
    try:
        base = runtime.build_inputs()
        cases = make_cases(base)
        base_hashes = {
            key: tensor_sha256(value)
            for key, value in base.items()
            if torch.is_tensor(value)
        }
        base_scale_bytes = {
            name: tensor_sha256(base[name])
            for name in ("x_scale", "weight_scale")
        }

        records: dict[str, Any] = {}
        for case_name, case_inputs in cases.items():
            reference = runtime.reference(case_inputs).observed
            torch.cuda.synchronize()
            candidate_records = {}
            for candidate_name, module in modules.items():
                snapshots = input_snapshots(case_inputs)
                candidate = module.run(case_inputs, runtime)
                torch.cuda.synchronize()
                output = output_record(torch, reference, candidate)
                output["inputs_immutable"] = snapshots_equal(
                    case_inputs, snapshots
                )
                output["output_aliases_input"] = any(
                    candidate.data_ptr() == value.data_ptr()
                    for value in case_inputs.values()
                    if torch.is_tensor(value)
                )
                candidate_records[candidate_name] = output
            records[case_name] = {
                "packed_scale_bytes": {
                    name: tensor_sha256(case_inputs[name])
                    for name in ("x_scale", "weight_scale")
                },
                "packed_scale_bytes_changed_from_random": {
                    name: (
                        tensor_sha256(case_inputs[name])
                        != base_scale_bytes[name]
                    )
                    for name in ("x_scale", "weight_scale")
                },
                "reference_sha256": tensor_sha256(reference),
                "candidates": candidate_records,
            }

        unsupported = {}
        wrong_shape = clone_inputs(base)
        wrong_shape["x_fp8"] = wrong_shape["x_fp8"][:-1]
        for candidate_name, module in modules.items():
            try:
                module.run(wrong_shape, runtime)
            except Exception as exc:
                unsupported[candidate_name] = {
                    "rejected": True,
                    "exception": type(exc).__name__,
                    "message": str(exc),
                }
            else:
                unsupported[candidate_name] = {
                    "rejected": False,
                    "exception": None,
                    "message": "unexpectedly accepted M4095",
                }

        passed = (
            all(
                item["shape_exact"]
                and item["dtype_exact"]
                and item["finite"]
                and item["allclose"]
                and item["inputs_immutable"]
                and not item["output_aliases_input"]
                for case in records.values()
                for item in case["candidates"].values()
            )
            and all(item["rejected"] for item in unsupported.values())
            and records["all_k128_groups_and_packed_words"][
                "packed_scale_bytes_changed_from_random"
            ]["x_scale"]
            and records["all_k128_groups_and_packed_words"][
                "packed_scale_bytes_changed_from_random"
            ]["weight_scale"]
            and records["changed_weight_and_scale"][
                "packed_scale_bytes_changed_from_random"
            ]["weight_scale"]
        )
        document = {
            "schema": "task12_candidate_correctness_matrix_v1",
            "passed": passed,
            "shape_mnk": [4096, 4096, 2048],
            "scale_abi": "packed int32 UE8M0, K128",
            "candidates": {
                name: {
                    "module": CANDIDATES[name],
                    "identity": getattr(
                        module, "CANDIDATE_IDENTITY", ""
                    ),
                    "configuration": getattr(
                        module, "CANDIDATE_CONFIGURATION", {}
                    ),
                    "source_artifacts": [
                        file_record(path)
                        for path in dict.fromkeys(
                            (
                                module.__file__,
                                *getattr(module, "ARTIFACT_PATHS", ()),
                            )
                        )
                    ],
                    "fallback": False,
                }
                for name, module in modules.items()
            },
            "base_input_sha256": base_hashes,
            "cases": records,
            "unsupported_m4095": unsupported,
            "coverage": [
                "random",
                "zero",
                "ramp",
                "extreme finite FP8",
                "FP8 exponent boundaries",
                "all sixteen K128 groups and both packed-scale tensors",
                "changed weight and weight scale",
                "first and last 128x128 output tiles",
                "input immutability",
                "output non-aliasing",
                "unsupported M rejection",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "passed": passed,
                    "cases": len(records),
                    "candidates": len(modules),
                    "max_abs_diff": {
                        candidate: max(
                            records[case]["candidates"][candidate][
                                "max_abs_diff"
                            ]
                            for case in records
                        )
                        for candidate in modules
                    },
                    "unsupported_rejected": all(
                        item["rejected"]
                        for item in unsupported.values()
                    ),
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
