#!/usr/bin/env python3
"""Adversarial correctness audit for one exact Task-10 CUTLASS binary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any


N = 4096
K = 2048
K_BLOCK = 128
PACKED_K = K // 512
CASES = (
    "random",
    "zero",
    "signed_ramp",
    "extreme_finite",
    "saturation_prone",
    "quantization_boundary",
    "packed_exponent_boundary",
    "all_k128_groups",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signed_word(bytes_: tuple[int, int, int, int]) -> int:
    word = sum(value << (8 * index) for index, value in enumerate(bytes_))
    return word if word < (1 << 31) else word - (1 << 32)


def set_words(torch: Any, scale: Any, words: list[tuple[int, int, int, int]]) -> None:
    if len(words) != PACKED_K:
        raise AssertionError("one packed word is required per K512")
    for column, bytes_ in enumerate(words):
        scale[:, column].fill_(signed_word(bytes_))


def repeat_fp8(torch: Any, tensor: Any, values: list[float]) -> None:
    values_tensor = torch.tensor(
        values, dtype=torch.bfloat16, device=tensor.device
    )
    indices = torch.arange(K, device=tensor.device) % len(values)
    pattern = values_tensor[indices].to(torch.float8_e4m3fn)
    tensor.copy_(pattern.expand(tensor.shape[0], K))


def restore_inputs(inputs: dict[str, Any], originals: dict[str, Any]) -> None:
    for name, original in originals.items():
        inputs[name].copy_(original)


def set_case(
    torch: Any,
    inputs: dict[str, Any],
    originals: dict[str, Any],
    case: str,
) -> None:
    restore_inputs(inputs, originals)
    x = inputs["x_fp8"]
    weight = inputs["weight_fp8"]
    x_scale = inputs["x_scale"]
    weight_scale = inputs["weight_scale"]
    if case == "random":
        return
    if case == "zero":
        x.zero_()
        weight.zero_()
        words = [(127, 127, 127, 127)] * PACKED_K
        set_words(torch, x_scale, words)
        set_words(torch, weight_scale, words)
        return
    if case == "signed_ramp":
        repeat_fp8(torch, x, [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
        repeat_fp8(torch, weight, [2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
        words = [(124, 124, 124, 124)] * PACKED_K
        set_words(torch, x_scale, words)
        set_words(torch, weight_scale, words)
        return
    if case == "extreme_finite":
        repeat_fp8(torch, x, [-448.0, 448.0])
        repeat_fp8(torch, weight, [448.0, -448.0, -448.0, 448.0])
        words = [(112, 112, 112, 112)] * PACKED_K
        set_words(torch, x_scale, words)
        set_words(torch, weight_scale, words)
        return
    if case == "saturation_prone":
        repeat_fp8(torch, x, [448.0, 416.0, 384.0])
        repeat_fp8(torch, weight, [448.0, 416.0, 384.0])
        words = [(118, 118, 118, 118)] * PACKED_K
        set_words(torch, x_scale, words)
        set_words(torch, weight_scale, words)
        return
    if case == "quantization_boundary":
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        values = torch.tensor(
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
        indices = torch.arange(K, device=x.device) % values.numel()
        caller = values[indices].expand(x.shape[0], K).clone()
        quantized, packed = sglang_per_token_group_quant_fp8(
            caller,
            K_BLOCK,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        x.copy_(quantized)
        x_scale.copy_(packed)
        repeat_fp8(torch, weight, [1.0, -1.0, 0.5, -0.5])
        set_words(
            torch,
            weight_scale,
            [(124, 124, 124, 124)] * PACKED_K,
        )
        return
    if case == "packed_exponent_boundary":
        repeat_fp8(torch, x, [1.0, -1.0, 0.5, -0.5])
        repeat_fp8(torch, weight, [0.5, -0.5, -1.0, 1.0])
        set_words(
            torch,
            x_scale,
            [
                (112, 120, 126, 128),
                (113, 121, 125, 127),
                (114, 122, 124, 126),
                (115, 123, 125, 127),
            ],
        )
        set_words(
            torch,
            weight_scale,
            [
                (128, 126, 120, 112),
                (127, 125, 121, 113),
                (126, 124, 122, 114),
                (127, 125, 123, 115),
            ],
        )
        return
    if case == "all_k128_groups":
        x.zero_()
        weight.zero_()
        for group in range(K // K_BLOCK):
            start = group * K_BLOCK
            value = float((group % 7) + 1) / 2.0
            x[:, start : start + K_BLOCK].fill_(value)
            weight[:, start : start + K_BLOCK].fill_(
                value if group % 2 == 0 else -value
            )
        set_words(
            torch,
            x_scale,
            [
                tuple(116 + 4 * word + lane for lane in range(4))
                for word in range(4)
            ],
        )
        set_words(
            torch,
            weight_scale,
            [
                tuple(127 - 4 * word - lane for lane in range(4))
                for word in range(4)
            ],
        )
        return
    raise AssertionError(f"unknown case {case}")


def scale_code_range(torch: Any, scale: Any) -> tuple[int, int]:
    words = scale.to(torch.int64) & 0xFFFFFFFF
    lanes = [(words >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    return (
        min(int(lane.min().item()) for lane in lanes),
        max(int(lane.max().item()) for lane in lanes),
    )


def ue8m0(code: int) -> float:
    return struct.unpack("<f", struct.pack("<I", code << 23))[0]


def high_precision_diagnostic(
    torch: Any,
    inputs: dict[str, Any],
    reference: Any,
    candidate: Any,
) -> dict[str, Any]:
    m = inputs["x_fp8"].shape[0]
    rows = tuple(dict.fromkeys((0, 1, m // 2, m - 1)))
    cols = (0, 1, N // 2, N - 1)
    x = inputs["x_fp8"][list(rows)].float().cpu().to(torch.float64)
    weight = (
        inputs["weight_fp8"][list(cols)].float().cpu().to(torch.float64)
    )
    x_scale = inputs["x_scale"][list(rows)].cpu()
    weight_scale = inputs["weight_scale"][list(cols)].cpu()
    samples = []
    for index, (row, col) in enumerate(zip(rows, cols, strict=True)):
        oracle = 0.0
        for block in range(K // K_BLOCK):
            start = block * K_BLOCK
            packed_index = block // 4
            shift = 8 * (block % 4)
            x_word = int(x_scale[index, packed_index].item()) & 0xFFFFFFFF
            w_word = (
                int(weight_scale[index, packed_index].item()) & 0xFFFFFFFF
            )
            dot = float(
                torch.dot(
                    x[index, start : start + K_BLOCK],
                    weight[index, start : start + K_BLOCK],
                )
            )
            oracle += (
                dot
                * ue8m0((x_word >> shift) & 0xFF)
                * ue8m0((w_word >> shift) & 0xFF)
            )
        oracle_bf16 = float(
            torch.tensor(oracle, dtype=torch.bfloat16).float().item()
        )
        samples.append(
            {
                "row": row,
                "col": col,
                "oracle_fp64_rounded_bf16": oracle_bf16,
                "stock_bf16": float(reference[row, col].float().item()),
                "candidate_bf16": float(
                    candidate[row, col].float().item()
                ),
            }
        )
    return {"sample_count": len(samples), "samples": samples}


def diff_report(torch: Any, reference: Any, candidate: Any) -> dict[str, Any]:
    from deep_gemm.testing import calc_diff

    ref = reference.float()
    cand = candidate.float()
    absolute = (ref - cand).abs()
    denominator = torch.maximum(ref.abs(), torch.tensor(1e-12, device=ref.device))
    relative = absolute / denominator
    return {
        "exact_mismatch_count": int((reference != candidate).sum().item()),
        "max_abs": float(absolute.max().item()),
        "max_rel": float(relative.max().item()),
        "calc_diff": float(calc_diff(candidate, reference)),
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
    manifest = json.loads(manifest_path.read_text())
    m = int(manifest["bucket_m"])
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
    runtime = Runtime(get_workload(f"linear_indexer_wq_b_decode_m{m}"))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        runtime._active_inputs = inputs
        originals = {
            name: inputs[name].clone()
            for name in (
                "x_fp8",
                "x_scale",
                "weight_fp8",
                "weight_scale",
            )
        }
        reports = []
        overall_pass = True
        for case in CASES:
            set_case(torch, inputs, originals, case)
            preserved = {
                name: inputs[name].clone() for name in originals
            }
            reference = _correctness_snapshot(
                runtime, inputs, lambda: runtime.reference(inputs)
            )
            candidate = _correctness_snapshot(
                runtime,
                inputs,
                lambda: _candidate_result(module, inputs, runtime),
            )
            tolerance_pass = True
            failure = None
            try:
                _compare(reference, candidate)
            except AssertionError as exc:
                tolerance_pass = False
                failure = str(exc)
                overall_pass = False

            poisoned = torch.full(
                (m, N),
                float("nan"),
                dtype=torch.bfloat16,
                device=runtime.device,
            )
            module._EXTENSION.run(
                inputs["weight_fp8"],
                inputs["weight_scale"],
                inputs["x_fp8"],
                inputs["x_scale"],
                poisoned,
            )
            torch.cuda.synchronize(runtime.device)
            poison_full = not bool(torch.isnan(poisoned).any().item())
            try:
                _compare(reference, TaskResult(poisoned))
                poison_tolerance_pass = True
            except AssertionError:
                poison_tolerance_pass = False
                overall_pass = False
            immutable = {
                name: bool(torch.equal(inputs[name], snapshot))
                for name, snapshot in preserved.items()
            }
            if not all(immutable.values()) or not poison_full:
                overall_pass = False
            reports.append(
                {
                    "case": case,
                    "status": "PASS" if tolerance_pass else "FAIL",
                    "failure": failure,
                    "tolerance_pass": tolerance_pass,
                    "poison_tolerance_pass": poison_tolerance_pass,
                    "poison_full_overwrite": poison_full,
                    "input_immutable": immutable,
                    "activation_scale_code_range": list(
                        scale_code_range(torch, inputs["x_scale"])
                    ),
                    "weight_scale_code_range": list(
                        scale_code_range(torch, inputs["weight_scale"])
                    ),
                    "difference": diff_report(
                        torch, reference.observed, candidate.observed
                    ),
                    "high_precision": high_precision_diagnostic(
                        torch,
                        inputs,
                        reference.observed,
                        candidate.observed,
                    ),
                }
            )

        mutation_reports = []
        set_case(torch, inputs, originals, "random")
        baseline = _correctness_snapshot(
            runtime,
            inputs,
            lambda: _candidate_result(module, inputs, runtime),
        ).observed
        for target in (
            "x_fp8",
            "weight_fp8",
            "x_scale",
            "weight_scale",
        ):
            restore_inputs(inputs, originals)
            if target == "x_fp8":
                inputs[target][:, :K_BLOCK].zero_()
            elif target == "weight_fp8":
                inputs[target][:128, :K_BLOCK].zero_()
            else:
                words = inputs[target].to(torch.int64) & 0xFFFFFFFF
                changed = (words[:, 0] ^ 0x00000001).to(torch.int32)
                inputs[target][:, 0].copy_(changed)
            reference = _correctness_snapshot(
                runtime, inputs, lambda: runtime.reference(inputs)
            )
            candidate = _correctness_snapshot(
                runtime,
                inputs,
                lambda: _candidate_result(module, inputs, runtime),
            )
            try:
                _compare(reference, candidate)
                tolerance_pass = True
                failure = None
            except AssertionError as exc:
                tolerance_pass = False
                failure = str(exc)
                overall_pass = False
            output_changed = not torch.equal(baseline, candidate.observed)
            if not output_changed:
                overall_pass = False
            mutation_reports.append(
                {
                    "target": target,
                    "tolerance_pass": tolerance_pass,
                    "failure": failure,
                    "candidate_output_changed": output_changed,
                    "difference": diff_report(
                        torch, reference.observed, candidate.observed
                    ),
                }
            )

        restore_inputs(inputs, originals)
        report = {
            "schema": "glm52-task10-cutlass-correctness-v1",
            "status": "PASS" if overall_pass else "FAIL",
            "manifest": manifest,
            "manifest_path": str(manifest_path),
            "manifest_sha256": sha256(manifest_path),
            "candidate": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
            "workload": runtime.workload.name,
            "fixed_tolerance": {"rtol": 0.02, "atol": 0.02},
            "cases": reports,
            "independent_mutations": mutation_reports,
            "extension_hits": module.extension_hits(),
            "accounting": runtime.accounting.render(module),
        }
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if overall_pass else 2
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
