#!/usr/bin/env python3
"""Fresh adversarial packed-input correctness for all Task 04 CUTLASS B1 tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_stats(torch, reference, candidate) -> dict[str, object]:
    reference_f = reference.float()
    candidate_f = candidate.float()
    difference = (reference_f - candidate_f).abs()
    mismatch = reference.ne(candidate)
    ref_nan = torch.isnan(reference_f)
    cand_nan = torch.isnan(candidate_f)
    ref_inf = torch.isinf(reference_f)
    cand_inf = torch.isinf(candidate_f)
    anomaly_positions_equal = bool(
        torch.equal(ref_nan, cand_nan) and torch.equal(ref_inf, cand_inf)
    )
    finite = bool(torch.isfinite(candidate_f).all().item())
    contract_exact = bool(
        anomaly_positions_equal
        and finite
        and torch.allclose(
            reference_f,
            candidate_f,
            rtol=2e-2,
            atol=2e-2,
            equal_nan=False,
        )
    )
    return {
        "bitwise": bool(not mismatch.any().item()),
        "contract_exact_rtol_2e_2_atol_2e_2": contract_exact,
        "anomaly_positions_equal": anomaly_positions_equal,
        "finite": finite,
        "mismatch_elements": int(mismatch.sum().item()),
        "elements": int(reference.numel()),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
    }


def _packed_scale_pattern(torch, rows: int, bias: int):
    row = torch.arange(rows, device="cuda", dtype=torch.int64)
    words = []
    for word_index in range(4):
        value = torch.zeros_like(row)
        for byte_index in range(4):
            exponent = 0x7B + (
                (row + bias + 2 * word_index + byte_index) % 5
            )
            value |= exponent << (8 * byte_index)
        words.append(value.to(torch.int32))
    return words


def _restore(tensors, snapshots) -> None:
    for name, snapshot in snapshots.items():
        tensors[name].copy_(snapshot)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch

    from serving_native.candidates import (
        attn_q_b_prefill_cutlass_b1_direct128 as direct128,
    )
    from serving_native.candidates import (
        attn_q_b_prefill_cutlass_b1_direct256 as direct256,
    )
    from serving_native.candidates import (
        attn_q_b_prefill_cutlass_b1_transpose128 as transpose128,
    )
    from serving_native.runner import Runtime, TaskResult, _clone_result
    from serving_native.workloads import get_workload

    workload = get_workload("linear_attn_q_b_prefill_m4096")
    runtime = Runtime(workload, "eager")
    variants = (
        ("direct_128", direct128),
        ("direct_256", direct256),
        ("transpose_128", transpose128),
    )
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        tensor_names = ("x_fp8", "weight_fp8", "x_scale", "weight_scale")
        production = {name: inputs[name].clone() for name in tensor_names}

        scenarios: dict[str, dict[str, object]] = {}
        for scenario in (
            "seeded_production_quantized",
            "zero_activation",
            "alternating_fp8_extrema",
            "row_and_byte_varying_packed_scales",
        ):
            _restore(inputs, production)
            if scenario == "zero_activation":
                inputs["x_fp8"].zero_()
            elif scenario == "alternating_fp8_extrema":
                maximum = float(torch.finfo(torch.float8_e4m3fn).max)
                inputs["x_fp8"].fill_(maximum)
                inputs["x_fp8"][:, 1::2].fill_(-maximum)
                inputs["weight_fp8"].fill_(-maximum)
                inputs["weight_fp8"][:, 2::4].fill_(maximum)
                inputs["weight_fp8"][:, 3::4].fill_(maximum)
                for scale_name in ("x_scale", "weight_scale"):
                    inputs[scale_name].fill_(0x7B7B7B7B)
            elif scenario == "row_and_byte_varying_packed_scales":
                for column, values in enumerate(
                    _packed_scale_pattern(torch, 4096, 0)
                ):
                    inputs["x_scale"][:, column].copy_(values)
                for column, values in enumerate(
                    _packed_scale_pattern(torch, 16384, 2)
                ):
                    inputs["weight_scale"][:, column].copy_(values)

            before = {name: inputs[name].clone() for name in tensor_names}
            runtime.prepare_inputs(inputs)
            reference = _clone_result(runtime.reference(inputs)).observed
            scenario_variants = {}
            for name, module in variants:
                runtime.prepare_inputs(inputs)
                value = module.run(inputs, runtime)
                candidate = (
                    value.observed if isinstance(value, TaskResult) else value
                )
                torch.cuda.synchronize(runtime.device)
                scenario_variants[name] = {
                    **_tensor_stats(torch, reference, candidate),
                    "identity": module.CANDIDATE_IDENTITY,
                    "configuration": module.CANDIDATE_CONFIGURATION,
                    "output_pointer": int(candidate.data_ptr()),
                }
            immutable = {
                name: bool(torch.equal(inputs[name], before[name]))
                for name in tensor_names
            }
            scenarios[scenario] = {
                "variants": scenario_variants,
                "inputs_and_scales_immutable": immutable,
            }

        passed = all(
            all(item["contract_exact_rtol_2e_2_atol_2e_2"]
                for item in scenario["variants"].values())
            and all(scenario["inputs_and_scales_immutable"].values())
            for scenario in scenarios.values()
        )
        document = {
            "schema": "task04_cutlass_b1_correctness_probe_v1",
            "passed": passed,
            "workload": workload.name,
            "fresh_production_packed_inputs": True,
            "reference": "stock SGLang packed-UE8M0 DeepGEMM",
            "scenarios": scenarios,
            "nonfinite_policy": (
                "Production q_b inputs are generated by the stock finite "
                "quantizer. NaN/Inf injection is outside the promotional ABI "
                "and is not converted into a candidate-only policy."
            ),
            "build": direct128.BUILD_METADATA,
            "artifacts": {
                "probe": {
                    "path": str(Path(__file__).resolve()),
                    "sha256": _sha256(Path(__file__).resolve()),
                },
                **{
                    name: {
                        "path": str(Path(module.__file__).resolve()),
                        "sha256": _sha256(Path(module.__file__).resolve()),
                    }
                    for name, module in variants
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
                    "passed": passed,
                    "scenarios": {
                        name: {
                            variant: {
                                "bitwise": result["bitwise"],
                                "contract_exact": result[
                                    "contract_exact_rtol_2e_2_atol_2e_2"
                                ],
                                "max_abs": result["max_abs"],
                            }
                            for variant, result in record["variants"].items()
                        }
                        for name, record in scenarios.items()
                    },
                },
                sort_keys=True,
            )
        )
        return 0 if passed else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
