"""Profile one pre-captured stock or fused graph without JIT/warmup noise."""

from __future__ import annotations

import argparse

import torch

from candidate import fused_v_apply_quant_into
from graph_probe import (
    HIDDEN,
    allocate_quant_outputs,
    capture,
    make_inputs,
    stock_into,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stock", "candidate"))
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--replays", type=int, default=1000)
    parser.add_argument("--block-k", type=int, default=128)
    parser.add_argument("--num-warps", type=int, default=8)
    parser.add_argument("--num-stages", type=int, default=2)
    args = parser.parse_args()

    a, b = make_inputs(args.rows)
    hidden = torch.empty(
        (args.rows, HIDDEN), device=a.device, dtype=torch.bfloat16
    )
    ref_values, ref_scales, _ = allocate_quant_outputs(args.rows, a.device)
    stock_graph, reference = capture(
        lambda: stock_into(a, b, hidden, ref_values, ref_scales)
    )

    values, _, storage = allocate_quant_outputs(args.rows, a.device)
    candidate_graph, candidate = capture(
        lambda: fused_v_apply_quant_into(
            a,
            b,
            values,
            storage,
            block_k=args.block_k,
            num_warps=args.num_warps,
            num_stages=args.num_stages,
        )
    )
    candidate_graph.replay()
    stock_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(candidate[0], reference[0])
    assert torch.equal(candidate[1], reference[1])

    graph = stock_graph if args.mode == "stock" else candidate_graph
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.replays):
        graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print(
        f"profiled mode={args.mode} rows={args.rows} replays={args.replays} "
        f"block_k={args.block_k} warps={args.num_warps} stages={args.num_stages}"
    )


if __name__ == "__main__":
    main()
