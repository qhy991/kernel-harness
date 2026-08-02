#!/usr/bin/env python3
"""Capture stock and fused post-MoE regions as separate CUDA graphs for nsys.

This is deliberately a profiler driver, not a latency benchmark.  The Harness
paired timer remains the performance gate; this script makes the launch nodes and
their device spans visible without mixing Python dispatch overhead into the claim.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from testbench.harness import glm52_ops  # noqa: E402


OP = "moe_shared_add_norm_quant_b300"


def _load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("profiled_shared_nq", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        type=Path,
        default=REPO / "serving_native/candidates/moe_shared_add_norm_quant_b300.py",
    )
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--S", type=int, default=32768)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--replays", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.M <= 0 or args.S <= 0 or args.warmup < 3 or args.replays <= 0:
        parser.error("M/S/replays must be positive and warmup must be at least 3")

    candidate = _load_candidate(args.candidate.resolve())
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    reference_inputs = glm52_ops.build_inputs(OP, "decode", args.M, args.S, device, 0)
    candidate_inputs = glm52_ops.build_inputs(OP, "decode", args.M, args.S, device, 0)

    def reference_call():
        return glm52_ops.reference(OP, "decode", reference_inputs)

    def candidate_call():
        return candidate.run(candidate_inputs)

    for _ in range(args.warmup):
        reference_call()
        candidate_call()
    torch.cuda.synchronize(device)

    # nsys should use --capture-range=cudaProfilerApi.  Starting before capture
    # preserves graph/node identity in the SQLite export; the two NVTX replay
    # ranges then identify the steady-state samples.
    torch.cuda.cudart().cudaProfilerStart()
    reference_graph, reference_result = _capture(reference_call)
    candidate_graph, candidate_result = _capture(candidate_call)
    torch.cuda.synchronize(device)

    torch.cuda.nvtx.range_push("reference_graph_replays")
    for _ in range(args.replays):
        reference_graph.replay()
    torch.cuda.synchronize(device)
    torch.cuda.nvtx.range_pop()

    torch.cuda.nvtx.range_push("candidate_graph_replays")
    for _ in range(args.replays):
        candidate_graph.replay()
    torch.cuda.synchronize(device)
    torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()

    # Keep graph-owned outputs alive until profiling is fully stopped.
    assert reference_result is not None and candidate_result is not None
    print(
        f"profiled M={args.M} S={args.S}: stock graph then candidate graph, "
        f"{args.replays} replays each",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
