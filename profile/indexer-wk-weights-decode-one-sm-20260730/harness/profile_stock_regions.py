#!/usr/bin/env python3
"""Emit NVTX ranges for Task 11 stock eager and captured-graph regions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SGLANG = ROOT.parent / "sglang"
sys.path.insert(0, str(SGLANG / "python"))
sys.path.insert(0, str(ROOT))

BOUNDARIES = (
    "projection",
    "projection_split",
    "k_store_gates",
    "prepare",
    "score_topk",
)
CACHE_BOUNDARIES = frozenset(("k_store_gates", "prepare", "score_topk"))


def reset(region: Any, boundary: str, stream: Any) -> None:
    if boundary in CACHE_BOUNDARIES:
        with region.torch.cuda.stream(stream):
            region.reset_cache(valid_history=boundary == "score_topk")


def capture(region: Any, boundary: str) -> tuple[Any, Any, Any]:
    torch = region.torch
    stream = torch.cuda.Stream(device=region.device)
    stream.wait_stream(torch.cuda.current_stream(region.device))
    fn = region.boundary(boundary, graph_mode=True)
    for _ in range(3):
        reset(region, boundary, stream)
        with torch.cuda.stream(stream):
            fn()
    stream.synchronize()
    reset(region, boundary, stream)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    stream.synchronize()
    return graph, output, stream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import torch

    from serving_native.contract_v2 import inspect_cuda_graph
    from serving_native.task11_region import Task11ProductionRegion

    rows: list[dict[str, Any]] = []
    for m in (16, 32):
        region = Task11ProductionRegion(m)
        primary = torch.cuda.Stream(device=region.device)
        primary.wait_stream(torch.cuda.current_stream(region.device))
        for boundary in BOUNDARIES:
            eager = region.boundary(boundary, graph_mode=False)
            for _ in range(3):
                reset(region, boundary, primary)
                with torch.cuda.stream(primary):
                    eager()
            primary.synchronize()
            reset(region, boundary, primary)
            with (
                torch.cuda.nvtx.range(f"task11/M{m}/eager/{boundary}"),
                torch.cuda.stream(primary),
            ):
                eager()
            primary.synchronize()
            rows.append(
                {
                    "m": m,
                    "mode": "eager",
                    "boundary": boundary,
                    "primary_stream": int(primary.cuda_stream),
                    "alternate_stream": int(region.indexer.alt_stream.cuda_stream),
                    "dual_stream_enabled": boundary in {"prepare", "score_topk"},
                }
            )

            graph, output, graph_stream = capture(region, boundary)
            del output
            reset(region, boundary, graph_stream)
            with (
                torch.cuda.nvtx.range(f"task11/M{m}/cuda_graph/{boundary}"),
                torch.cuda.stream(graph_stream),
            ):
                graph.replay()
            graph_stream.synchronize()
            rows.append(
                {
                    "m": m,
                    "mode": "cuda_graph",
                    "boundary": boundary,
                    "graph_stream": int(graph_stream.cuda_stream),
                    "dual_stream_enabled": False,
                    "graph": inspect_cuda_graph(graph.raw_cuda_graph()),
                }
            )
        region.close()
    result = {
        "schema": "glm52-task11-stock-nsys-ranges-v1",
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "rows": rows,
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(output_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
