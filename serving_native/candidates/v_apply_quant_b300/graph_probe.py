"""CUDA Graph timing for the real BF16 V-apply -> o_proj quant region."""

from __future__ import annotations

import itertools
import os
import statistics

import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    _run_per_token_group_quant_8bit_kernel,
    create_per_token_group_quant_fp8_output_scale,
    fp8_max,
    fp8_min,
)

from candidate import fused_v_apply_quant_into

HEADS = 64
K = 512
N = 256
HIDDEN = HEADS * N
ROWS = (1, 2, 4, 8, 12, 16)


def make_inputs(rows: int):
    torch.manual_seed(20260802 + rows)
    a_parent = torch.randn(
        (rows, HEADS, K), device="cuda", dtype=torch.bfloat16
    )
    b_parent = torch.randn(
        (HEADS, N, K), device="cuda", dtype=torch.bfloat16
    )
    return a_parent.transpose(0, 1), b_parent.transpose(-2, -1)


def allocate_quant_outputs(rows: int, device: torch.device):
    values = torch.empty(
        (rows, HIDDEN), device=device, dtype=torch.float8_e4m3fn
    )
    scales = create_per_token_group_quant_fp8_output_scale(
        x_shape=values.shape,
        device=device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    storage = torch.empty(
        (32, (rows + 3) // 4 * 4), device=device, dtype=torch.int32
    )
    return values, scales, storage


def stock_into(a, b, hidden, values, scales):
    rows = a.shape[1]
    torch.bmm(
        a,
        b,
        out=hidden.view(rows, HEADS, N).transpose(0, 1),
    )
    _run_per_token_group_quant_8bit_kernel(
        hidden,
        values,
        scales,
        128,
        1.0e-10,
        fp8_min,
        fp8_max,
        column_major_scales=True,
        scale_ue8m0=True,
        fuse_silu_and_mul=False,
        masked_m=None,
        enable_v2=None,
    )
    return values, scales


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    torch.cuda.synchronize()
    return graph, outputs


def capture_with_device_events(fn):
    """Capture timing events *inside* the graph around the tested region.

    Events recorded outside ``graph.replay()`` can observe graph-launch latency
    without waiting for all internal graph streams.  That produced an impossible
    ~6.16 us result for a fused kernel whose profiled device duration was ~8.9 us.
    Event nodes inside the graph preserve its dependencies and measure the
    actual first-start-to-last-finish device interval.
    """
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        begin.record()
        outputs = fn()
        end.record()
    torch.cuda.synchronize()
    return graph, outputs, begin, end


def graph_us(graph, repeat=11, inner=200):
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(inner):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0 / inner)
    return samples


def graph_device_us(graph, begin, end, repeat=21):
    samples = []
    for _ in range(repeat):
        graph.replay()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0)
    return samples


def main():
    print("device", torch.cuda.get_device_name(), torch.version.cuda)
    selected_rows = tuple(
        int(value) for value in os.getenv("VAPPLY_ROWS", "1,2,4,8,12,16").split(",")
    )
    assert all(rows in ROWS for rows in selected_rows)
    variants = (
        list(itertools.product((32, 64, 128), (4, 8), (2, 3, 4)))
        if os.getenv("VAPPLY_TUNE", "0") == "1"
        else [(128, 8, 2)]
    )
    for rows in selected_rows:
        a, b = make_inputs(rows)
        hidden = torch.empty(
            (rows, HIDDEN), device=a.device, dtype=torch.bfloat16
        )
        ref_values, ref_scales, _ = allocate_quant_outputs(rows, a.device)
        stock_graph, reference, stock_begin, stock_end = capture_with_device_events(
            lambda: stock_into(a, b, hidden, ref_values, ref_scales)
        )
        stock_samples = graph_device_us(
            stock_graph, stock_begin, stock_end
        )
        stock_median = statistics.median(stock_samples)
        print(
            f"M={rows:2d} stock_device_us={stock_median:.5f} "
            f"range=[{min(stock_samples):.5f},{max(stock_samples):.5f}]"
        )

        ranked = []
        for block_k, warps, stages in variants:
            values, _, storage = allocate_quant_outputs(rows, a.device)
            (
                candidate_graph,
                candidate,
                candidate_begin,
                candidate_end,
            ) = capture_with_device_events(
                lambda block_k=block_k, warps=warps, stages=stages: fused_v_apply_quant_into(
                    a,
                    b,
                    values,
                    storage,
                    block_k=block_k,
                    num_warps=warps,
                    num_stages=stages,
                )
            )
            candidate_graph.replay()
            stock_graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(candidate[0], reference[0])
            assert torch.equal(candidate[1], reference[1])
            samples = graph_device_us(
                candidate_graph, candidate_begin, candidate_end
            )
            median = statistics.median(samples)
            ranked.append((median, block_k, warps, stages, samples))
        ranked.sort()
        for median, block_k, warps, stages, samples in ranked[:5]:
            print(
                f"  BK={block_k:3d} W={warps} S={stages} "
                f"candidate_us={median:.5f} speedup={stock_median / median:.5f} "
                f"range=[{min(samples):.5f},{max(samples):.5f}]"
            )


if __name__ == "__main__":
    main()
