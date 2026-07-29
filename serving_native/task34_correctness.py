#!/usr/bin/env python3
"""Untimed full-shape correctness and graph-topology filter for Task 34."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(os.environ["SGLANG_ROOT"]).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.contract_v2 import (
    collect_hardware_provenance,
    git_repository,
    inspect_cuda_graph,
    utc_now,
)

M = 4096
E = 256
TACTICS = ("T1", "T2", "T3")
PATTERNS = (
    "random",
    "zero",
    "ramp",
    "alternating",
    "small",
    "large",
    "exact_tie",
    "near_tie",
    "nonfinite",
)


def _fixture(torch: Any, pattern: str, device: Any) -> tuple[Any, Any]:
    generator = torch.Generator(device=device)
    generator.manual_seed(20260729)
    if pattern == "random":
        logits = (
            torch.randn(
                (M, E), device=device, dtype=torch.float32, generator=generator
            )
            * 0.1
        )
        bias = (
            torch.randn((E,), device=device, dtype=torch.float32, generator=generator)
            * 0.02
        )
    elif pattern == "zero" or pattern == "exact_tie":
        logits = torch.zeros((M, E), device=device, dtype=torch.float32)
        bias = torch.zeros((E,), device=device, dtype=torch.float32)
    elif pattern == "ramp":
        logits = torch.linspace(
            -8.0, 8.0, E, device=device, dtype=torch.float32
        ).repeat(M, 1)
        bias = torch.linspace(
            0.01, -0.01, E, device=device, dtype=torch.float32
        )
    elif pattern == "alternating":
        row = torch.where(
            torch.arange(E, device=device) % 2 == 0,
            torch.tensor(4.0, device=device),
            torch.tensor(-4.0, device=device),
        ).to(torch.float32)
        logits = row.repeat(M, 1)
        bias = torch.zeros((E,), device=device, dtype=torch.float32)
    elif pattern == "small":
        logits = (
            torch.randn(
                (M, E), device=device, dtype=torch.float32, generator=generator
            )
            * 1e-6
        )
        bias = torch.arange(E, device=device, dtype=torch.float32) * 1e-7
    elif pattern == "large":
        logits = torch.linspace(
            -80.0, 80.0, E, device=device, dtype=torch.float32
        ).repeat(M, 1)
        bias = torch.zeros((E,), device=device, dtype=torch.float32)
    elif pattern == "near_tie":
        logits = torch.zeros((M, E), device=device, dtype=torch.float32)
        bias = torch.zeros((E,), device=device, dtype=torch.float32)
        bias[:16] = torch.arange(16, 0, -1, device=device, dtype=torch.float32) * (
            2.0**-23
        )
    elif pattern == "nonfinite":
        logits = torch.linspace(
            -8.0, 8.0, E, device=device, dtype=torch.float32
        ).repeat(M, 1)
        bias = torch.zeros((E,), device=device, dtype=torch.float32)
        logits[:, 3] = float("nan")
        logits[:, 7] = float("inf")
        logits[:, 11] = -float("inf")
        bias[13] = float("nan")
    else:
        raise ValueError(pattern)
    return logits, bias


def _compare(torch: Any, stock: tuple[Any, Any], candidate: tuple[Any, Any]):
    stock_weights, stock_ids = stock
    candidate_weights, candidate_ids = candidate
    stock_bits = stock_weights.contiguous().view(torch.int32)
    candidate_bits = candidate_weights.contiguous().view(torch.int32)
    ids_exact = bool(torch.equal(stock_ids, candidate_ids))
    weights_bit_exact = bool(torch.equal(stock_bits, candidate_bits))
    return {
        "ids_exact": ids_exact,
        "weights_bit_exact": weights_bit_exact,
        "different_id_elements": int((stock_ids != candidate_ids).sum().item()),
        "different_weight_elements": int(
            (stock_bits != candidate_bits).sum().item()
        ),
        "passes": ids_exact and weights_bit_exact,
    }


def _capture(torch: Any, fn: Any) -> dict[str, Any]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    graph.replay()
    stream.synchronize()
    details = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    details["output_ptrs"] = [int(tensor.data_ptr()) for tensor in output]
    kernel_nodes = [
        node
        for node in details["nodes"]
        if "KERNEL" in str(node.get("type", "")).upper()
    ]
    if len(details["nodes"]) != 1 or len(kernel_nodes) != 1:
        raise RuntimeError(
            f"Task34 leaf graph must contain one kernel node, got {details['nodes']}"
        )
    return details


def run() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Task34 correctness requires a leased B200")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("run Task34 correctness through with_flexible_gpu.sh")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    import sglang.jit_kernel.moe_fused_gate as triton_gate_module
    import sglang.srt.layers.moe.topk as topk_module
    from sglang.jit_kernel.glm52_router_sigmoid_topk import (
        glm52_router_sigmoid_topk,
    )

    hidden = torch.zeros((M, 1), device=device, dtype=torch.bfloat16)

    def stock(logits: Any, bias: Any) -> tuple[Any, Any]:
        return topk_module.biased_grouped_topk_gpu(
            hidden,
            logits,
            bias,
            topk=8,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            num_fused_shared_experts=0,
            routed_scaling_factor=2.5,
            apply_routed_scaling_factor_on_output=False,
        )

    original_flashinfer = topk_module.fused_topk_deepseek
    original_triton_gate = triton_gate_module.moe_fused_gate
    if original_flashinfer is None:
        raise RuntimeError("FlashInfer must be importable to prove predicate rejection")
    flashinfer_hits = 0
    triton_hits = 0

    def counted_flashinfer(*args: Any, **kwargs: Any) -> Any:
        nonlocal flashinfer_hits
        flashinfer_hits += 1
        return original_flashinfer(*args, **kwargs)

    def counted_triton(*args: Any, **kwargs: Any) -> Any:
        nonlocal triton_hits
        triton_hits += 1
        return original_triton_gate(*args, **kwargs)

    probe_logits, probe_bias = _fixture(torch, "random", device)
    topk_module.fused_topk_deepseek = counted_flashinfer
    triton_gate_module.moe_fused_gate = counted_triton
    try:
        stock(probe_logits, probe_bias)
    finally:
        topk_module.fused_topk_deepseek = original_flashinfer
        triton_gate_module.moe_fused_gate = original_triton_gate
    if flashinfer_hits != 0 or triton_hits != 1:
        raise RuntimeError(
            "production reachability drifted: "
            f"flashinfer={flashinfer_hits}, unified_triton={triton_hits}"
        )

    cases: dict[str, Any] = {}
    all_exact = True
    for pattern in PATTERNS:
        logits, bias = _fixture(torch, pattern, device)
        stock_output = stock(logits, bias)
        pattern_record: dict[str, Any] = {}
        for tactic in TACTICS:
            candidate_output = glm52_router_sigmoid_topk(
                logits, bias, tactic=tactic
            )
            torch.cuda.synchronize(device)
            comparison = _compare(torch, stock_output, candidate_output)
            all_exact = all_exact and comparison["passes"]
            pattern_record[tactic] = comparison
        if pattern == "exact_tie":
            expected = torch.arange(8, device=device, dtype=torch.int32).expand(
                M, 8
            )
            if not torch.equal(stock_output[1], expected):
                raise RuntimeError("stock low-ID exact-tie ordering drifted")
            pattern_record["stock_tie_policy"] = "lowest-expert-id-order"
        cases[pattern] = pattern_record
    if not all_exact:
        raise RuntimeError("one or more Task34 full-shape cases are not bit-exact")

    graph_logits, graph_bias = _fixture(torch, "random", device)
    graphs = {
        "stock": _capture(torch, lambda: stock(graph_logits, graph_bias)),
    }
    for tactic in TACTICS:
        graphs[tactic] = _capture(
            torch,
            lambda tactic=tactic: glm52_router_sigmoid_topk(
                graph_logits, graph_bias, tactic=tactic
            ),
        )

    return {
        "schema": "glm52_task34_correctness_v1",
        "created_utc": utc_now(),
        "task": 34,
        "shape": {"m": M, "experts": E, "topk": 8},
        "timing_samples_collected": False,
        "production_reachability": {
            "flashinfer_hit_count": flashinfer_hits,
            "unified_triton_hit_count": triton_hits,
        },
        "all_cases_bit_exact": all_exact,
        "cases": cases,
        "graphs": graphs,
        "repositories": {
            "kernel_harness": git_repository(REPO_ROOT),
            "sglang": git_repository(SGLANG_ROOT),
        },
        "hardware": collect_hardware_provenance(torch, device),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    result = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "all_cases_bit_exact": result["all_cases_bit_exact"],
                "production_reachability": result["production_reachability"],
                "graph_nodes": {
                    key: len(value["nodes"]) for key, value in result["graphs"].items()
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
