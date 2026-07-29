#!/usr/bin/env python3
"""Fresh-input correctness, direct-output, and graph gate for Task 08 B2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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

M = 4096
MERGED_N = 4096
FUSED_N = 2048
K = 6144
PACKED_SCALE_WORDS = K // 128 // 4
REL_TOL = 2.01 / 128
ABS_TOL_FACTOR = 1e-4
NEAR_ZERO_FLOOR = 1e-3
DIFF_TOL = 5e-6


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _calc_diff(reference: Any, value: Any) -> float:
    reference_d = reference.double()
    value_d = value.double()
    denominator = (reference_d.square() + value_d.square()).sum()
    if float(denominator.item()) == 0.0:
        return 0.0
    return float(
        (
            1.0
            - 2.0
            * (reference_d * value_d).sum()
            / denominator
        ).item()
    )


def _compare(torch: Any, reference: Any, value: Any) -> dict[str, Any]:
    reference_f = reference.float()
    value_f = value.float()
    anomaly_positions_equal = all(
        bool(torch.equal(reference_mask, value_mask))
        for reference_mask, value_mask in (
            (torch.isnan(reference_f), torch.isnan(value_f)),
            (torch.isposinf(reference_f), torch.isposinf(value_f)),
            (torch.isneginf(reference_f), torch.isneginf(value_f)),
        )
    )
    jointly_finite = torch.isfinite(reference_f) & torch.isfinite(value_f)
    clean_reference = reference_f.masked_fill(~jointly_finite, 0.0)
    clean_value = value_f.masked_fill(~jointly_finite, 0.0)
    raw_abs = (clean_reference - clean_value).abs()
    raw_rel = raw_abs / (clean_reference.abs() + 1e-6)
    abs_tol = max(
        ABS_TOL_FACTOR * float(clean_reference.abs().max().item()),
        NEAR_ZERO_FLOOR,
    )
    pass_mask = (raw_abs < abs_tol) | (raw_rel < REL_TOL)
    elementwise_failed = int((~pass_mask).sum().item())
    calc_diff = _calc_diff(clean_reference, clean_value)
    passed = (
        anomaly_positions_equal
        and elementwise_failed == 0
        and abs(calc_diff) <= DIFF_TOL
    )
    return {
        "passed": passed,
        "anomaly_positions_equal": anomaly_positions_equal,
        "elementwise_failed": elementwise_failed,
        "elements": int(reference.numel()),
        "max_abs_err": float(raw_abs.max().item()),
        "max_rel_err": float(raw_rel.max().item()),
        "abs_tol": abs_tol,
        "rel_tol": REL_TOL,
        "calc_diff": calc_diff,
        "diff_tol": DIFF_TOL,
        "bitwise": bool(torch.equal(reference, value)),
        "finite": bool(torch.isfinite(value).all().item()),
    }


def _output_contract(tensor: Any) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "pointer": int(tensor.data_ptr()),
        "passes": (
            str(tensor.dtype) == "torch.bfloat16"
            and tuple(tensor.shape) == (M, FUSED_N)
            and tuple(tensor.stride()) == (FUSED_N, 1)
            and tensor.storage_offset() == 0
        ),
    }


def _build_inputs(torch: Any, stock: Any) -> dict[str, Any]:
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        transform_scale_ue8m0,
    )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(2026072909)
    x_bf16 = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight_bf16 = (
        torch.randn(
            (MERGED_N, K),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        * (K**-0.5)
    )
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        x_bf16,
        128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    weight_fp8, weight_scale_blocks = (
        stock.utils.math.per_block_cast_to_fp8(
            weight_bf16,
            use_ue8m0=True,
            gran_k=128,
        )
    )
    weight_scale = transform_scale_ue8m0(
        weight_scale_blocks,
        mn=MERGED_N,
    )
    return {
        "x_bf16": x_bf16,
        "x_fp8": x_fp8,
        "x_scale": x_scale,
        "weight_fp8": weight_fp8,
        "weight_scale": weight_scale,
    }


def _reference(torch: Any, stock: Any, sgl_kernel: Any, inputs: dict[str, Any]):
    gate_up = torch.empty(
        (M, MERGED_N),
        device="cuda",
        dtype=torch.bfloat16,
    )
    output = torch.empty(
        (M, FUSED_N),
        device="cuda",
        dtype=torch.bfloat16,
    )
    gate_up.fill_(float("nan"))
    output.fill_(float("nan"))
    stock.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["weight_fp8"], inputs["weight_scale"]),
        gate_up,
        compiled_dims="nk",
    )
    sgl_kernel.silu_and_mul(gate_up, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import deep_gemm as stock
    import sgl_kernel

    from serving_native.candidates.task08_deep_gemm import (
        BUILD_METADATA,
        DEEP_GEMM as candidate,
        source_artifacts,
    )
    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.task08_performance import (
        _initialize_production_pdl,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 probe requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(stock, candidate)
    if (
        candidate.get_num_sms() != stock.get_num_sms()
        or candidate.get_pdl() != stock.get_pdl()
    ):
        raise RuntimeError(
            "Task08 candidate and stock must inherit identical SM/PDL controls"
        )
    inputs = _build_inputs(torch, stock)
    abi = {
        "x_bf16": {
            "dtype": str(inputs["x_bf16"].dtype),
            "shape": list(inputs["x_bf16"].shape),
            "stride": list(inputs["x_bf16"].stride()),
        },
        "x_fp8": {
            "dtype": str(inputs["x_fp8"].dtype),
            "shape": list(inputs["x_fp8"].shape),
            "stride": list(inputs["x_fp8"].stride()),
        },
        "x_scale": {
            "dtype": str(inputs["x_scale"].dtype),
            "shape": list(inputs["x_scale"].shape),
            "stride": list(inputs["x_scale"].stride()),
        },
        "weight_fp8": {
            "dtype": str(inputs["weight_fp8"].dtype),
            "shape": list(inputs["weight_fp8"].shape),
            "stride": list(inputs["weight_fp8"].stride()),
        },
        "weight_scale": {
            "dtype": str(inputs["weight_scale"].dtype),
            "shape": list(inputs["weight_scale"].shape),
            "stride": list(inputs["weight_scale"].stride()),
        },
    }
    abi["passes"] = (
        tuple(inputs["x_bf16"].shape) == (M, K)
        and inputs["x_bf16"].is_contiguous()
        and tuple(inputs["x_fp8"].shape) == (M, K)
        and inputs["x_fp8"].is_contiguous()
        and tuple(inputs["x_scale"].shape) == (M, PACKED_SCALE_WORDS)
        and tuple(inputs["x_scale"].stride()) == (1, M)
        and tuple(inputs["weight_fp8"].shape) == (MERGED_N, K)
        and inputs["weight_fp8"].is_contiguous()
        and tuple(inputs["weight_scale"].shape)
        == (MERGED_N, PACKED_SCALE_WORDS)
        and tuple(inputs["weight_scale"].stride()) == (1, MERGED_N)
    )
    snapshots = {
        name: value.clone()
        for name, value in inputs.items()
        if name != "x_bf16"
    }
    original_x = inputs["x_fp8"].clone()
    reference = _reference(torch, stock, sgl_kernel, inputs)
    torch.cuda.synchronize()

    output = torch.empty(
        (M, FUSED_N),
        device="cuda",
        dtype=torch.bfloat16,
    )
    output_pointer = int(output.data_ptr())
    output.fill_(float("nan"))
    stream = torch.cuda.Stream(device="cuda")
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        candidate.fp8_gemm_nt_task08_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            output,
        )
    stream.synchronize()
    current.wait_stream(stream)
    eager = _compare(torch, reference, output)
    contract = _output_contract(output)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        candidate.fp8_gemm_nt_task08_gated_dual(
            (inputs["x_fp8"], inputs["x_scale"]),
            (inputs["weight_fp8"], inputs["weight_scale"]),
            output,
        )
    stream.synchronize()
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    kernel_nodes = [
        node for node in inspected["nodes"] if "KERNEL" in node["type"]
    ]

    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    current.wait_stream(stream)
    original_replay = _compare(torch, reference, output)

    inputs["x_fp8"].zero_()
    mutated_reference = _reference(torch, stock, sgl_kernel, inputs)
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    current.wait_stream(stream)
    mutated_replay = _compare(torch, mutated_reference, output)
    mutation_changed_output = bool(
        not torch.equal(reference, mutated_reference)
    )

    inputs["x_fp8"].copy_(original_x)
    output.fill_(float("nan"))
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    current.wait_stream(stream)
    restored_replay = _compare(torch, reference, output)

    clusters = [node["cluster"] for node in kernel_nodes]
    inputs_immutable = all(
        torch.equal(inputs[name], snapshot)
        for name, snapshot in snapshots.items()
    )
    actual_two_cta_cluster = (
        len(kernel_nodes) == 1
        and clusters in ([[1, 2, 1]], [[2, 1, 1]])
    )
    passed = (
        abi["passes"]
        and eager["passed"]
        and contract["passes"]
        and output_pointer == output.data_ptr()
        and inputs_immutable
        and actual_two_cta_cluster
        and not inspected["forbidden_nodes"]
        and original_replay["passed"]
        and mutated_replay["passed"]
        and restored_replay["passed"]
        and mutation_changed_output
    )
    document = {
        "schema": "task08_b2_correctness_graph_v1",
        "passed": passed,
        "reference": "current-source DeepGEMM nk -> stock sgl_kernel SwiGLU",
        "candidate": "explicit task08 two-SM gated dual GEMM + FP32 SwiGLU",
        "fresh_production_packed_inputs": True,
        "non_default_stream": True,
        "no_bf16_n4096_candidate_argument_or_intermediate": True,
        "candidate_graph_kernel_count": len(kernel_nodes),
        "candidate_graph": inspected,
        "clusters": clusters,
        "actual_two_cta_cluster": actual_two_cta_cluster,
        "abi": abi,
        "eager": eager,
        "output_contract": contract,
        "caller_output_pointer_stable": output_pointer == output.data_ptr(),
        "inputs_immutable": inputs_immutable,
        "original_replay": original_replay,
        "mutated_replay": mutated_replay,
        "restored_replay": restored_replay,
        "mutation_changed_output": mutation_changed_output,
        "controls": {
            "stock_num_sms": stock.get_num_sms(),
            "candidate_num_sms": candidate.get_num_sms(),
            "stock_pdl": stock.get_pdl(),
            "candidate_pdl": candidate.get_pdl(),
            "production_pdl_initialization": pdl,
        },
        "build": BUILD_METADATA,
        "artifacts": {
            str(path): _sha256(path) for path in source_artifacts()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "eager": eager,
                "clusters": clusters,
                "kernel_nodes": len(kernel_nodes),
                "grid": [
                    node["grid"]
                    for node in kernel_nodes
                ],
                "block": [
                    node["block"]
                    for node in kernel_nodes
                ],
                "graph_liveness": (
                    original_replay["passed"]
                    and mutated_replay["passed"]
                    and restored_replay["passed"]
                    and mutation_changed_output
                ),
                "inputs_immutable": inputs_immutable,
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
