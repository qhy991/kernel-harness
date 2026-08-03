#!/usr/bin/env python3
"""Capture one M=1 candidate/reference graph pair for an nsys kernel breakdown."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from functools import partial
from pathlib import Path

import torch


REPO = Path(os.getenv("KERNEL_HARNESS_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "testbench" / "harness"))

import glm52_ops as ops  # noqa: E402


def clone_inputs(inputs):
    return {
        key: (value.clone() if torch.is_tensor(value) else value)
        for key, value in inputs.items()
    }


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("profile_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run


def capture(fn, original):
    static = clone_inputs(original)
    for _ in range(4):
        ops.poison(static)
        fn(static)
    torch.cuda.synchronize()
    ops.poison(static)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(static)
    torch.cuda.synchronize()
    return graph, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--replays", type=int, default=200)
    args = parser.parse_args()

    inputs = ops.build_inputs(
        "post_attn_norm_router_b300", "decode", 1, 32768, "cuda:0", 0
    )
    candidate = load_candidate(args.candidate.resolve())
    reference = partial(ops.reference, "post_attn_norm_router_b300", "decode")
    reference_graph, reference_output = capture(reference, inputs)
    candidate_graph, candidate_output = capture(candidate, inputs)
    del reference_output, candidate_output

    for _ in range(20):
        reference_graph.replay()
        candidate_graph.replay()
    torch.cuda.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.replays):
        reference_graph.replay()
        candidate_graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
