#!/usr/bin/env python3
"""Probe the reachable Task 32 stock unified Triton gate.

This is a diagnostic, not a promotion benchmark.  It resolves production
reachability, exact output behavior, eager kernel identities, CUDA Graph nodes,
and stock latency before Task 32 candidate code is written.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")).resolve()
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.contract_v2 import (
    collect_hardware_provenance,
    git_repository,
    inspect_cuda_graph,
    profile_cuda_callable,
    utc_now,
)


def _tensor_contract(tensor: Any) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "device": str(tensor.device),
        "storage_offset": int(tensor.storage_offset()),
        "data_ptr": int(tensor.data_ptr()),
        "contiguous": bool(tensor.is_contiguous()),
    }


def _output_comparison(torch: Any, stock: tuple[Any, Any], other: tuple[Any, Any]):
    stock_weights, stock_ids = stock
    other_weights, other_ids = other
    stock_bits = stock_weights.contiguous().view(torch.int32)
    other_bits = other_weights.contiguous().view(torch.int32)
    bit_distance = (stock_bits.to(torch.int64) - other_bits.to(torch.int64)).abs()
    absolute = (stock_weights - other_weights).abs()
    return {
        "ids_exact": bool(torch.equal(stock_ids, other_ids)),
        "weights_bit_exact": bool(torch.equal(stock_weights, other_weights)),
        "different_weight_elements": int(torch.count_nonzero(stock_bits != other_bits)),
        "max_positive_float_bit_distance": int(bit_distance.max().item()),
        "max_abs_weight_difference": float(absolute.max().item()),
        "stock_weights_all_finite": bool(torch.isfinite(stock_weights).all().item()),
        "other_weights_all_finite": bool(torch.isfinite(other_weights).all().item()),
    }


def _event_samples_ms(
    torch: Any,
    first: Callable[[], Any],
    second: Callable[[], Any],
    *,
    pairs: int = 20,
) -> dict[str, Any]:
    samples = {"first": [], "second": []}
    for pair in range(pairs):
        order = (("first", first), ("second", second))
        if pair % 2:
            order = tuple(reversed(order))
        for name, fn in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            samples[name].append(float(start.elapsed_time(end)))
    return {
        "timer": "diagnostic CUDA events, alternating AB/BA, one call per sample",
        "pairs": pairs,
        "first_ms": samples["first"],
        "second_ms": samples["second"],
        "first_median_ms": statistics.median(samples["first"]),
        "second_median_ms": statistics.median(samples["second"]),
        "median_ratio_first_over_second": (
            statistics.median(samples["first"]) / statistics.median(samples["second"])
        ),
    }


def _capture_graph(torch: Any, fn: Callable[[], tuple[Any, Any]]) -> dict[str, Any]:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.stream(stream):
        fn()
    stream.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        captured = fn()
    graph.replay()
    stream.synchronize()
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    inspected["raw_graph_handle"] = int(graph.raw_cuda_graph())
    inspected["output"] = [_tensor_contract(item) for item in captured]
    return inspected


def _fixture(
    torch: Any,
    *,
    m: int,
    kind: str,
    device: Any,
) -> tuple[Any, Any, Any]:
    generator = torch.Generator(device=device)
    generator.manual_seed(20260729 + m)
    hidden = torch.randn(
        (m, 6144),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    if kind == "random":
        logits = (
            torch.randn(
                (m, 256),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            * 0.1
        )
        bias = (
            torch.randn(
                (256,),
                device=device,
                dtype=torch.float32,
                generator=generator,
            )
            * 0.02
        )
    elif kind == "ties":
        logits = torch.zeros((m, 256), device=device, dtype=torch.float32)
        bias = torch.zeros((256,), device=device, dtype=torch.float32)
    elif kind == "nonfinite":
        logits = torch.linspace(
            -8.0,
            8.0,
            256,
            device=device,
            dtype=torch.float32,
        ).repeat(m, 1)
        bias = torch.zeros((256,), device=device, dtype=torch.float32)
        logits[:, 3] = float("nan")
        logits[:, 7] = float("inf")
        logits[:, 11] = -float("inf")
        bias[13] = float("nan")
    else:
        raise ValueError(kind)
    return hidden, logits, bias


def run_probe() -> dict[str, Any]:
    import flashinfer
    import torch
    import triton

    if not torch.cuda.is_available():
        raise RuntimeError("Task 32 probe requires a leased CUDA device")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("use with_flexible_gpu.sh for Task 32 GPU work")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    import sglang.jit_kernel.moe_fused_gate as triton_gate_module
    import sglang.srt.layers.moe.topk as topk_module

    if topk_module.fused_topk_deepseek is None:
        raise RuntimeError(
            "FlashInfer must be present so Task 32 proves predicate rejection, "
            "not import unavailability"
        )

    result: dict[str, Any] = {
        "schema": "glm52_task32_stock_probe_v2",
        "created_utc": utc_now(),
        "diagnostic_only": True,
        "repositories": {
            "kernel_harness": git_repository(REPO_ROOT),
            "sglang": git_repository(SGLANG_ROOT),
        },
        "software": {
            "python": sys.executable,
            "torch": torch.__version__,
            "triton": triton.__version__,
            "flashinfer": flashinfer.__version__,
            "topk_module": topk_module.__file__,
            "fused_topk_deepseek": str(topk_module.fused_topk_deepseek),
            "stock_moe_fused_gate": str(triton_gate_module.moe_fused_gate),
        },
        "hardware": collect_hardware_provenance(torch, device),
        "buckets": {},
    }

    for m in (16, 32):
        hidden, logits, bias = _fixture(torch, m=m, kind="random", device=device)
        original_flashinfer = topk_module.fused_topk_deepseek
        original_triton_gate = triton_gate_module.moe_fused_gate

        def stock(
            hidden: Any = hidden,
            logits: Any = logits,
            bias: Any = bias,
        ) -> tuple[Any, Any]:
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

        def direct_stock_control(
            logits: Any = logits,
            bias: Any = bias,
            original_triton_gate: Any = original_triton_gate,
        ) -> tuple[Any, Any]:
            return original_triton_gate(
                logits,
                bias,
                8,
                scoring_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=False,
                num_expert_group=1,
                topk_group=1,
            )

        # Prove that the earlier FlashInfer branch is rejected by its grouped
        # capacity predicate and that the later unified Triton branch is hit.
        # Restore both symbols before profiling or timing.
        flashinfer_hit_count = 0
        triton_hit_count = 0

        def counted_flashinfer(
            *args: Any,
            original_flashinfer: Any = original_flashinfer,
            **kwargs: Any,
        ) -> Any:
            nonlocal flashinfer_hit_count
            flashinfer_hit_count += 1
            return original_flashinfer(*args, **kwargs)

        def counted_triton(
            *args: Any,
            original_triton_gate: Any = original_triton_gate,
            **kwargs: Any,
        ) -> Any:
            nonlocal triton_hit_count
            triton_hit_count += 1
            return original_triton_gate(*args, **kwargs)

        topk_module.fused_topk_deepseek = counted_flashinfer
        triton_gate_module.moe_fused_gate = counted_triton
        try:
            stock_hit = stock()
        finally:
            topk_module.fused_topk_deepseek = original_flashinfer
            triton_gate_module.moe_fused_gate = original_triton_gate
        if flashinfer_hit_count != 0:
            raise AssertionError(
                "FlashInfer must be predicate-rejected for GLM-5.2 group1/K8, "
                f"got {flashinfer_hit_count} hits"
            )
        if triton_hit_count != 1:
            raise AssertionError(
                f"expected one unified Triton production hit, got {triton_hit_count}"
            )

        # Materialize the production wrapper and direct identity control before
        # any graph capture or timing.
        stock_out = stock()
        direct_out = direct_stock_control()
        torch.cuda.synchronize(device)

        fixtures: dict[str, Any] = {}
        for kind in ("random", "ties", "nonfinite"):
            fixture_hidden, fixture_logits, fixture_bias = _fixture(
                torch,
                m=m,
                kind=kind,
                device=device,
            )
            fixture_stock = topk_module.biased_grouped_topk_gpu(
                fixture_hidden,
                fixture_logits,
                fixture_bias,
                topk=8,
                renormalize=True,
                num_expert_group=1,
                topk_group=1,
                num_fused_shared_experts=0,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=False,
            )
            fixture_direct = original_triton_gate(
                fixture_logits,
                fixture_bias,
                8,
                scoring_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=False,
                num_expert_group=1,
                topk_group=1,
            )
            torch.cuda.synchronize(device)
            fixtures[kind] = {
                "comparison": _output_comparison(
                    torch,
                    fixture_stock,
                    fixture_direct,
                ),
                "stock_first_row_ids": fixture_stock[1][0].tolist(),
                "stock_first_row_weights": fixture_stock[0][0].tolist(),
                "direct_first_row_ids": fixture_direct[1][0].tolist(),
                "direct_first_row_weights": fixture_direct[0][0].tolist(),
            }

        result["buckets"][f"m{m}"] = {
            "production_flashinfer_hit_count": flashinfer_hit_count,
            "production_unified_triton_hit_count": triton_hit_count,
            "input": {
                "hidden": _tensor_contract(hidden),
                "logits": _tensor_contract(logits),
                "bias": _tensor_contract(bias),
            },
            "stock_output": [_tensor_contract(item) for item in stock_hit],
            "direct_stock_output": [_tensor_contract(item) for item in direct_out],
            "random_comparison": _output_comparison(torch, stock_out, direct_out),
            "fixtures": fixtures,
            "eager_profiles": {
                "stock": profile_cuda_callable(torch, stock),
                "direct_stock_control": profile_cuda_callable(
                    torch, direct_stock_control
                ),
            },
            "cuda_graphs": {
                "stock": _capture_graph(torch, stock),
                "direct_stock_control": _capture_graph(torch, direct_stock_control),
            },
            "diagnostic_timing": _event_samples_ms(
                torch,
                stock,
                direct_stock_control,
            ),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = run_probe()
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
