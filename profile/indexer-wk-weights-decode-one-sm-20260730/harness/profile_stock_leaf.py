#!/usr/bin/env python3
"""Launch exactly one profiled stock wk_weights projection for Nsight Compute."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SGLANG = ROOT.parent / "sglang"
sys.path.insert(0, str(SGLANG / "python"))
sys.path.insert(0, str(ROOT))


def digest(tensor) -> str:
    import torch

    raw = tensor.detach().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(raw.cpu().numpy().tobytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["SGLANG_GLM52_OPT"] = "0"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "serving_safe"

    import torch

    from serving_native.task11_region import Task11ProductionRegion

    region = Task11ProductionRegion(args.m)
    stream = torch.cuda.Stream(device=region.device)
    stream.wait_stream(torch.cuda.current_stream(region.device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            region.run_projection()
    stream.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    with torch.cuda.stream(stream):
        output = region.run_projection()
    stream.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    result = {
        "schema": "glm52-task11-stock-leaf-ncu-launch-v1",
        "m": args.m,
        "stream": int(stream.cuda_stream),
        "stream_is_non_default": int(stream.cuda_stream)
        != int(torch.cuda.default_stream(region.device).cuda_stream),
        "output": {
            "shape": list(output.shape),
            "dtype": str(output.dtype),
            "sha256": digest(output),
        },
        "region": region.manifest(),
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"m": args.m, "output": str(output_path)}))
    region.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
