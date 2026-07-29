#!/usr/bin/env python3
"""Adversarial correctness audit for one exact Task-05 CUTLASS binary."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any


M = 4096
N = 6144
K = 16384
K_BLOCK = 128
PACKED_K = K // 512
CASES = (
    "random",
    "zero",
    "ramp",
    "extreme_finite",
    "quantization_boundary",
    "packed_exponent_boundary",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signed_word(bytes_: tuple[int, int, int, int]) -> int:
    word = sum(value << (8 * index) for index, value in enumerate(bytes_))
    return word if word < (1 << 31) else word - (1 << 32)


def _repeat_words(torch: Any, scale: Any, bytes_: tuple[int, int, int, int]) -> None:
    word = _signed_word(bytes_)
    scale.copy_(
        torch.full(
            (scale.shape[0], scale.shape[1]),
            word,
            dtype=torch.int32,
            device=scale.device,
        )
    )


def _repeat_fp8(torch: Any, tensor: Any, values: list[float]) -> None:
    values_tensor = torch.tensor(values, dtype=torch.bfloat16, device=tensor.device)
    indices = torch.arange(K, device=tensor.device) % len(values)
    pattern = values_tensor[indices].to(torch.float8_e4m3fn)
    tensor.copy_(pattern.expand(tensor.shape[0], K))


def _set_case(torch: Any, inputs: dict[str, Any], case: str) -> None:
    x = inputs["x_fp8"]
    weight = inputs["weight_fp8"]
    x_scale = inputs["x_scale"]
    weight_scale = inputs["weight_scale"]
    if case == "random":
        return
    if case == "zero":
        x.zero_()
        weight.zero_()
        _repeat_words(torch, x_scale, (127, 127, 127, 127))
        _repeat_words(torch, weight_scale, (127, 127, 127, 127))
        return
    if case == "ramp":
        _repeat_fp8(torch, x, [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
        _repeat_fp8(torch, weight, [2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
        _repeat_words(torch, x_scale, (124, 124, 124, 124))
        _repeat_words(torch, weight_scale, (124, 124, 124, 124))
        return
    if case == "extreme_finite":
        _repeat_fp8(torch, x, [-448.0, 448.0])
        _repeat_fp8(torch, weight, [448.0, -448.0, -448.0, 448.0])
        _repeat_words(torch, x_scale, (112, 112, 112, 112))
        _repeat_words(torch, weight_scale, (112, 112, 112, 112))
        return
    if case == "quantization_boundary":
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        boundary_values = torch.tensor(
            [
                -2.0,
                -1.015625,
                -1.01171875,
                -1.0078125,
                -1.0,
                0.0,
                1.0,
                1.0078125,
                1.01171875,
                1.015625,
                2.0,
            ],
            dtype=torch.bfloat16,
            device=x.device,
        )
        indices = torch.arange(K, device=x.device) % boundary_values.numel()
        caller_row = boundary_values[indices]
        caller = caller_row.expand(M, K).clone()
        quantized, packed_scale = sglang_per_token_group_quant_fp8(
            caller,
            K_BLOCK,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        x.copy_(quantized)
        x_scale.copy_(packed_scale)
        _repeat_fp8(torch, weight, [1.0, -1.0, 0.5, -0.5])
        _repeat_words(torch, weight_scale, (124, 124, 124, 124))
        del caller, quantized, packed_scale
        return
    if case == "packed_exponent_boundary":
        _repeat_fp8(torch, x, [1.0, -1.0, 0.5, -0.5])
        _repeat_fp8(torch, weight, [0.5, -0.5, -1.0, 1.0])
        # Distinct bytes exercise all four K128 lanes in every packed word.
        _repeat_words(torch, x_scale, (112, 120, 126, 128))
        _repeat_words(torch, weight_scale, (128, 126, 120, 112))
        return
    raise AssertionError(f"unknown case {case}")


def _scale_code_range(torch: Any, scale: Any) -> tuple[int, int]:
    words = scale.to(torch.int64) & 0xFFFFFFFF
    lanes = [(words >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    return (
        min(int(lane.min().item()) for lane in lanes),
        max(int(lane.max().item()) for lane in lanes),
    )


def _ue8m0(code: int) -> float:
    return struct.unpack("<f", struct.pack("<I", code << 23))[0]


def _oracle_diagnostic(
    torch: Any,
    inputs: dict[str, Any],
    reference: Any,
    candidate: Any,
) -> dict[str, Any]:
    rows = (0, 1, M // 2, M - 1)
    cols = (0, 1, N // 2, N - 1)
    x = inputs["x_fp8"][list(rows)].float().cpu().to(torch.float64)
    weight = inputs["weight_fp8"][list(cols)].float().cpu().to(torch.float64)
    x_scale = inputs["x_scale"][list(rows)].cpu()
    weight_scale = inputs["weight_scale"][list(cols)].cpu()
    samples = []
    max_candidate_abs = 0.0
    max_candidate_rel = 0.0
    max_stock_abs = 0.0
    max_stock_rel = 0.0
    for index, (row, col) in enumerate(zip(rows, cols)):
        oracle = 0.0
        for block in range(K // K_BLOCK):
            start = block * K_BLOCK
            stop = start + K_BLOCK
            packed_index = block // 4
            shift = 8 * (block % 4)
            x_word = int(x_scale[index, packed_index].item()) & 0xFFFFFFFF
            w_word = int(weight_scale[index, packed_index].item()) & 0xFFFFFFFF
            x_sf = _ue8m0((x_word >> shift) & 0xFF)
            w_sf = _ue8m0((w_word >> shift) & 0xFF)
            dot = float(torch.dot(x[index, start:stop], weight[index, start:stop]))
            oracle += dot * x_sf * w_sf
        oracle_bf16 = float(torch.tensor(oracle, dtype=torch.bfloat16).float().item())
        stock_value = float(reference[row, col].float().item())
        candidate_value = float(candidate[row, col].float().item())
        candidate_abs = abs(candidate_value - oracle_bf16)
        stock_abs = abs(stock_value - oracle_bf16)
        denominator = max(abs(oracle_bf16), 1e-12)
        candidate_rel = candidate_abs / denominator
        stock_rel = stock_abs / denominator
        max_candidate_abs = max(max_candidate_abs, candidate_abs)
        max_candidate_rel = max(max_candidate_rel, candidate_rel)
        max_stock_abs = max(max_stock_abs, stock_abs)
        max_stock_rel = max(max_stock_rel, stock_rel)
        samples.append(
            {
                "row": row,
                "col": col,
                "oracle_fp64_rounded_bf16": oracle_bf16,
                "stock_bf16": stock_value,
                "candidate_bf16": candidate_value,
                "stock_abs_diff": stock_abs,
                "candidate_abs_diff": candidate_abs,
            }
        )
    return {
        "sample_count": len(samples),
        "max_stock_abs_diff": max_stock_abs,
        "max_stock_rel_diff": max_stock_rel,
        "max_candidate_abs_diff": max_candidate_abs,
        "max_candidate_rel_diff": max_candidate_rel,
        "samples": samples,
    }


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
    os.environ["TASK05_CUTLASS_MANIFEST"] = str(manifest_path)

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
        _prepare_candidate,
    )
    from serving_native.workloads import get_workload

    module = _load_candidate(str(candidate_path))
    assert module is not None
    runtime = Runtime(get_workload("linear_attn_o_prefill_m4096"))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        _prepare_candidate(module, inputs, runtime)
        reports = []
        for case in CASES:
            _set_case(torch, inputs, case)
            preserved = {
                name: inputs[name].clone()
                for name in ("x_fp8", "x_scale", "weight_fp8", "weight_scale")
            }

            runtime.accounting.phase = f"adversarial_{case}_stock"
            stock = _correctness_snapshot(
                runtime,
                inputs,
                lambda: runtime.reference(inputs),
            )
            if not all(torch.equal(inputs[name], value) for name, value in preserved.items()):
                raise AssertionError(f"{case}: stock mutated a GEMM input")

            runtime.accounting.phase = f"adversarial_{case}_candidate"
            candidate = _correctness_snapshot(
                runtime,
                inputs,
                lambda: _candidate_result(module, inputs, runtime),
            )
            _compare(stock, candidate)
            if not all(torch.equal(inputs[name], value) for name, value in preserved.items()):
                raise AssertionError(f"{case}: candidate mutated a GEMM input")

            poisoned = torch.full(
                (M, N),
                float("nan"),
                dtype=torch.bfloat16,
                device=runtime.device,
            )
            module._EXTENSION.run(
                *module._ordered_extension_args(
                    inputs["x_fp8"],
                    inputs["x_scale"],
                    inputs["weight_fp8"],
                    inputs["weight_scale"],
                    poisoned,
                )
            )
            torch.cuda.synchronize(runtime.device)
            if bool(torch.isnan(poisoned).any().item()):
                raise AssertionError(f"{case}: poisoned output was not fully overwritten")
            _compare(stock, TaskResult(poisoned))

            observed = candidate.observed
            if (
                observed.dtype != torch.bfloat16
                or tuple(observed.shape) != (M, N)
                or tuple(observed.stride()) != (N, 1)
            ):
                raise AssertionError(f"{case}: candidate output ABI drift")
            reports.append(
                {
                    "case": case,
                    "status": "PASS",
                    "input_immutable": True,
                    "packed_scales_immutable": True,
                    "poison_full_overwrite": True,
                    "output": {
                        "dtype": str(observed.dtype),
                        "shape": list(observed.shape),
                        "stride": list(observed.stride()),
                    },
                    "activation_scale_code_range": list(
                        _scale_code_range(torch, inputs["x_scale"])
                    ),
                    "weight_scale_code_range": list(
                        _scale_code_range(torch, inputs["weight_scale"])
                    ),
                    "high_precision_diagnostic": _oracle_diagnostic(
                        torch,
                        inputs,
                        stock.observed,
                        observed,
                    ),
                }
            )
            del preserved, stock, candidate, poisoned

        manifest = json.loads(manifest_path.read_text())
        result = {
            "schema": "glm52-task05-cutlass-correctness-v1",
            "status": "PASS",
            "candidate": str(candidate_path),
            "candidate_sha256": _sha256(candidate_path),
            "manifest": manifest,
            "manifest_sha256": _sha256(manifest_path),
            "cases": reports,
            "accounting": runtime.accounting.render(module),
        }
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
