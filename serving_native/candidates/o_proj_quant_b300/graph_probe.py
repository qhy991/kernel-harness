"""Preallocated single-node CUDA-graph timing for stock and block variants."""

from __future__ import annotations

import argparse
import statistics

import torch
from sglang.kernels.ops.quantization import fp8_kernel

import candidate


def capture_repeated(fn, nodes: int) -> torch.cuda.CUDAGraph:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            fn()
    return graph


def replay_us(
    graph: torch.cuda.CUDAGraph, *, nodes: int, repeat: int, replays: int
) -> list[float]:
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeat):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000.0 / (nodes * replays))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--nodes", type=int, default=64)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()

    torch.manual_seed(20260802)
    hidden = torch.randn(
        (args.rows, 16384), device="cuda", dtype=torch.bfloat16
    )
    outputs = {
        name: candidate._alloc_outputs(args.rows, 16384, hidden.device)
        for name in ("stock", "gpb16", "gpb32", "gpb64", "gpb128")
    }

    def stock() -> None:
        values, scales = outputs["stock"]
        fp8_kernel._run_per_token_group_quant_8bit_kernel(
            hidden,
            values,
            scales,
            128,
            1e-10,
            -448.0,
            448.0,
            column_major_scales=True,
            scale_ue8m0=True,
            fuse_silu_and_mul=False,
            masked_m=None,
            enable_v2=True,
        )

    calls = {"stock": stock}
    for groups_per_block in (16, 32, 64, 128):
        values, scales = outputs[f"gpb{groups_per_block}"]

        def launch(
            groups_per_block=groups_per_block,
            values=values,
            scales=scales,
        ) -> None:
            candidate._ext.o_proj_quant_ue8m0(
                hidden, values, scales, groups_per_block
            )

        calls[f"gpb{groups_per_block}"] = launch

    stock()
    torch.cuda.synchronize()
    ref_values, ref_scales = outputs["stock"]
    for name, fn in calls.items():
        fn()
        torch.cuda.synchronize()
        values, scales = outputs[name]
        print(
            name,
            "value_mismatches=", int((values != ref_values).sum()),
            "scale_mismatches=", int((scales != ref_scales).sum()),
        )

    for name, fn in calls.items():
        graph = capture_repeated(fn, args.nodes)
        samples = replay_us(
            graph,
            nodes=args.nodes,
            repeat=args.repeat,
            replays=args.replays,
        )
        print(
            name,
            "median_us=", statistics.median(samples),
            "samples_us=", [round(value, 5) for value in samples],
        )


if __name__ == "__main__":
    main()
