#!/usr/bin/env python3
"""Evaluate packed indexer.wq_b tile variants through fused query quantization."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any


KERNEL_HARNESS_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness"
)
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))

os.environ["SGLANG_GLM52_OPT"] = "0"

from serving_native.runner import Runtime  # noqa: E402
from serving_native.workloads import get_workload  # noqa: E402
from testbench.harness.glm52_ops import calc_diff  # noqa: E402


CONFIGS = (
    ("bn16_w2_s8", 16, 2, 8),
    ("bn32_w2_s8", 32, 2, 8),
    ("bn32_w4_s8", 32, 4, 8),
    ("bn64_w4_s8", 64, 4, 8),
    ("bn64_w8_s8", 64, 8, 8),
    ("bn128_w4_s8", 128, 4, 8),
    ("bn128_w8_s8", 128, 8, 8),
)


def _metrics(reference, candidate) -> dict[str, Any]:
    import torch

    ref = reference.float()
    cand = candidate.float()
    diff = (ref - cand).abs()
    return {
        "elements": reference.numel(),
        "exact_mismatch_count": int((ref != cand).sum().item()),
        "max_abs_error": float(diff.max().item()),
        "mean_abs_error": float(diff.mean().item()),
        "calc_diff": float(calc_diff(ref, cand)),
        "strict_allclose": bool(
            torch.allclose(ref, cand, rtol=2e-2, atol=2e-2)
        ),
    }


class _VariantMethod:
    def __init__(
        self,
        torch_module,
        block_n: int,
        num_warps: int,
        num_stages: int,
    ):
        self.torch = torch_module
        self.block_n = block_n
        self.num_warps = num_warps
        self.num_stages = num_stages

    def apply(self, layer, x, bias=None):
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )
        from sglang.srt.layers.glm52_opt.kernels.indexer_wq_b_packed import (
            run_indexer_wq_b_packed,
        )

        input_2d = x.view(-1, x.shape[-1])
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input_2d,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        out = self.torch.empty(
            (input_2d.shape[0], layer.weight.shape[0]),
            device=input_2d.device,
            dtype=input_2d.dtype,
        )
        supported = run_indexer_wq_b_packed(
            q_input,
            layer.weight,
            x_scale,
            layer.weight_scale_inv,
            out,
            block_n=self.block_n,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        if not supported:
            raise RuntimeError("fixed M16 tile variant unexpectedly rejected ABI")
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], layer.weight.shape[0])


def _measure_graph(runtime: Runtime, graph) -> float:
    start = runtime.torch.cuda.Event(enable_timing=True)
    end = runtime.torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end))


def _measure_paired_graphs(
    runtime: Runtime, reference_graph, candidate_graph, repeat: int
) -> tuple[list[float], list[float]]:
    reference_values = []
    candidate_values = []
    for index in range(repeat):
        if index % 2 == 0:
            reference_value = _measure_graph(runtime, reference_graph)
            candidate_value = _measure_graph(runtime, candidate_graph)
        else:
            candidate_value = _measure_graph(runtime, candidate_graph)
            reference_value = _measure_graph(runtime, reference_graph)
        reference_values.append(reference_value)
        candidate_values.append(candidate_value)
    return reference_values, candidate_values


def evaluate(repeat: int) -> dict[str, Any]:
    import torch

    task = "indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream"
    runtime = Runtime(get_workload(task))
    try:
        inputs = runtime.build_inputs()
        region = runtime._indexer_region
        assert region is not None

        runtime.prepare_inputs(inputs, cache_poison=0x5A)
        reference = region.run(candidate=False)
        torch.cuda.synchronize(runtime.device)
        reference = {key: value.clone() for key, value in reference.items()}

        # The stock graph is captured once. Variant graphs include the exact
        # activation quantization, GEMM, fused Q/K work, and stream dependencies.
        runtime.prepare_inputs(inputs, cache_poison=0x69)
        reference_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(reference_graph):
            region.run(candidate=False)
        for _ in range(20):
            reference_graph.replay()
        torch.cuda.synchronize(runtime.device)

        rows = []
        for name, block_n, num_warps, num_stages in CONFIGS:
            region.candidate_wq.quant_method = _VariantMethod(
                torch, block_n, num_warps, num_stages
            )
            try:
                runtime.prepare_inputs(inputs, cache_poison=0xC3)
                candidate = region.run(candidate=True)
                torch.cuda.synchronize(runtime.device)
                candidate = {
                    key: value.clone() for key, value in candidate.items()
                }

                runtime.prepare_inputs(inputs, cache_poison=0x96)
                candidate_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(candidate_graph):
                    region.run(candidate=True)
                for _ in range(20):
                    candidate_graph.replay()
                torch.cuda.synchronize(runtime.device)
                reference_samples, candidate_samples = _measure_paired_graphs(
                    runtime, reference_graph, candidate_graph, repeat
                )
                paired = [
                    ref / cand
                    for ref, cand in zip(reference_samples, candidate_samples)
                ]
                rows.append(
                    {
                        "name": name,
                        "block_n": block_n,
                        "num_warps": num_warps,
                        "num_stages": num_stages,
                        "status": "completed",
                        "linear_bf16": _metrics(
                            region.stock_wq(inputs["q_lora"])[0],
                            region.candidate_wq(inputs["q_lora"])[0],
                        ),
                        "query_fp8": _metrics(
                            reference["q_fp8"], candidate["q_fp8"]
                        ),
                        "weights": _metrics(
                            reference["weights"], candidate["weights"]
                        ),
                        "cache_k": _metrics(
                            reference["index_k_cache_written"],
                            candidate["index_k_cache_written"],
                        ),
                        "cache_scale": _metrics(
                            reference["index_k_scale_written"],
                            candidate["index_k_scale_written"],
                        ),
                        "region_graph_reference_median_ms": statistics.median(
                            reference_samples
                        ),
                        "region_graph_candidate_median_ms": statistics.median(
                            candidate_samples
                        ),
                        "region_graph_paired_p50_speedup": statistics.median(
                            paired
                        ),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "name": name,
                        "block_n": block_n,
                        "num_warps": num_warps,
                        "num_stages": num_stages,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        return {
            "task": task,
            "repeat": repeat,
            "strict_gate": {"rtol": 2e-2, "atol": 2e-2},
            "note": (
                "Region timing is diagnostic for variants that fail query "
                "correctness and cannot support promotion."
            ),
            "variants": rows,
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = evaluate(args.repeat)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
