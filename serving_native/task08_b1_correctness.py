#!/usr/bin/env python3
"""Fresh-input correctness and graph-geometry gate for Task 08 CUTLASS B1."""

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
N = 4096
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


def _calc_diff(torch: Any, reference: Any, value: Any) -> float:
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
    finite = torch.isfinite(reference_f) & torch.isfinite(value_f)
    clean_reference = reference_f.masked_fill(~finite, 0.0)
    clean_value = value_f.masked_fill(~finite, 0.0)
    raw_abs = (clean_reference - clean_value).abs()
    raw_rel = raw_abs / (clean_reference.abs() + 1e-6)
    abs_tol = max(
        ABS_TOL_FACTOR * float(clean_reference.abs().max().item()),
        NEAR_ZERO_FLOOR,
    )
    pass_mask = (raw_abs < abs_tol) | (raw_rel < REL_TOL)
    elementwise_failed = int((~pass_mask).sum().item())
    calc_diff = _calc_diff(torch, clean_reference, clean_value)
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
            and tuple(tensor.shape) == (M, N)
            and tuple(tensor.stride()) == (N, 1)
            and tensor.storage_offset() == 0
        ),
    }


def _build_inputs(torch: Any) -> dict[str, Any]:
    import deep_gemm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        transform_scale_ue8m0,
    )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(2026072908)
    x_bf16 = torch.randn(
        (M, K),
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    weight_bf16 = (
        torch.randn(
            (N, K),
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
        deep_gemm.utils.math.per_block_cast_to_fp8(
            weight_bf16,
            use_ue8m0=True,
            gran_k=128,
        )
    )
    weight_scale = transform_scale_ue8m0(weight_scale_blocks, mn=N)
    return {
        "x_bf16": x_bf16,
        "x_fp8": x_fp8,
        "x_scale": x_scale,
        "weight_fp8": weight_fp8,
        "weight_scale": weight_scale,
    }


def _abi(inputs: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name in ("x_bf16", "x_fp8", "x_scale", "weight_fp8", "weight_scale"):
        tensor = inputs[name]
        result[name] = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "stride": list(tensor.stride()),
            "contiguous": bool(tensor.is_contiguous()),
        }
    result["passes"] = (
        tuple(inputs["x_bf16"].shape) == (M, K)
        and str(inputs["x_bf16"].dtype) == "torch.bfloat16"
        and inputs["x_bf16"].is_contiguous()
        and tuple(inputs["x_fp8"].shape) == (M, K)
        and str(inputs["x_fp8"].dtype) == "torch.float8_e4m3fn"
        and inputs["x_fp8"].is_contiguous()
        and tuple(inputs["x_scale"].shape) == (M, PACKED_SCALE_WORDS)
        and tuple(inputs["x_scale"].stride()) == (1, M)
        and str(inputs["x_scale"].dtype) == "torch.int32"
        and tuple(inputs["weight_fp8"].shape) == (N, K)
        and str(inputs["weight_fp8"].dtype) == "torch.float8_e4m3fn"
        and inputs["weight_fp8"].is_contiguous()
        and tuple(inputs["weight_scale"].shape)
        == (N, PACKED_SCALE_WORDS)
        and tuple(inputs["weight_scale"].stride()) == (1, N)
        and str(inputs["weight_scale"].dtype) == "torch.int32"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import deep_gemm

    from serving_native.candidates.task08_cutlass_b1 import (
        BUILD_METADATA,
        MODULE,
    )
    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.task08_performance import (
        _initialize_production_pdl,
    )

    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task08 probe requires one scheduler-selected logical GPU"
        )
    pdl = _initialize_production_pdl(deep_gemm)
    if not bool(MODULE.pdl):
        raise RuntimeError("Task08 CUTLASS B1 must launch with PDL enabled")
    inputs = _build_inputs(torch)
    abi = _abi(inputs)
    packed_a = (inputs["x_fp8"], inputs["x_scale"])
    packed_b = (inputs["weight_fp8"], inputs["weight_scale"])
    stock = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    stock.fill_(float("nan"))
    deep_gemm.fp8_gemm_nt(packed_a, packed_b, stock, compiled_dims="nk")
    torch.cuda.synchronize()
    if not bool(torch.isfinite(stock).all().item()):
        raise AssertionError("stock output poison was not fully overwritten")

    immutable = {
        name: value.clone()
        for name, value in inputs.items()
        if name != "x_bf16"
    }
    original_x = inputs["x_fp8"].clone()
    variants = {}
    for tile, launch in (
        ("128x128x128", MODULE.run_128),
        ("128x256x128", MODULE.run_256),
    ):
        output = torch.empty_like(stock)
        pointer = int(output.data_ptr())
        stream = torch.cuda.Stream(device="cuda")
        current = torch.cuda.current_stream()
        stream.wait_stream(current)
        output.fill_(float("nan"))
        with torch.cuda.stream(stream):
            launch(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                output,
            )
        stream.synchronize()
        current.wait_stream(stream)
        eager = _compare(torch, stock, output)
        eager_contract = _output_contract(output)

        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            launch(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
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
        original_replay = _compare(torch, stock, output)

        inputs["x_fp8"].zero_()
        mutated_stock = torch.empty_like(stock)
        deep_gemm.fp8_gemm_nt(
            (inputs["x_fp8"], inputs["x_scale"]),
            packed_b,
            mutated_stock,
            compiled_dims="nk",
        )
        output.fill_(float("nan"))
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        mutated_replay = _compare(torch, mutated_stock, output)
        mutation_changed_output = bool(not torch.equal(stock, mutated_stock))

        inputs["x_fp8"].copy_(original_x)
        output.fill_(float("nan"))
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        current.wait_stream(stream)
        restored_replay = _compare(torch, stock, output)

        clusters = [node["cluster"] for node in kernel_nodes]
        variants[tile] = {
            "eager": eager,
            "eager_output_contract": eager_contract,
            "caller_output_pointer_stable": pointer == output.data_ptr(),
            "graph": inspected,
            "kernel_node_count": len(kernel_nodes),
            "clusters": clusters,
            "actual_cluster_2x1x1": (
                len(kernel_nodes) == 1 and clusters == [[2, 1, 1]]
            ),
            "original_replay": original_replay,
            "mutated_replay": mutated_replay,
            "restored_replay": restored_replay,
            "mutation_changed_output": mutation_changed_output,
        }

    inputs_immutable = all(
        torch.equal(inputs[name], snapshot)
        for name, snapshot in immutable.items()
    )
    passed = (
        abi["passes"]
        and inputs_immutable
        and all(
            item["eager"]["passed"]
            and item["eager_output_contract"]["passes"]
            and item["caller_output_pointer_stable"]
            and item["actual_cluster_2x1x1"]
            and item["original_replay"]["passed"]
            and item["mutated_replay"]["passed"]
            and item["restored_replay"]["passed"]
            and item["mutation_changed_output"]
            and not item["graph"]["forbidden_nodes"]
            for item in variants.values()
        )
    )
    document = {
        "schema": "task08_cutlass_b1_correctness_graph_v1",
        "passed": passed,
        "reference": "current-source DeepGEMM compiled_dims=nk",
        "fresh_production_packed_inputs": True,
        "non_default_stream": True,
        "production_pdl": {
            "stock": pdl,
            "cutlass_launch_with_pdl": bool(MODULE.pdl),
        },
        "abi": abi,
        "inputs_immutable": inputs_immutable,
        "variants": variants,
        "build": BUILD_METADATA,
        "artifacts": {
            "probe": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "module": {
                "path": BUILD_METADATA["module_path"],
                "sha256": BUILD_METADATA["module_sha256"],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "abi": abi["passes"],
                "inputs_immutable": inputs_immutable,
                "variants": {
                    key: {
                        "eager": value["eager"],
                        "clusters": value["clusters"],
                        "grid": [
                            node["grid"]
                            for node in value["graph"]["nodes"]
                            if "grid" in node
                        ],
                        "block": [
                            node["block"]
                            for node in value["graph"]["nodes"]
                            if "block" in node
                        ],
                        "graph_liveness": (
                            value["original_replay"]["passed"]
                            and value["mutated_replay"]["passed"]
                            and value["restored_replay"]["passed"]
                            and value["mutation_changed_output"]
                        ),
                    }
                    for key, value in variants.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
