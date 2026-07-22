#!/usr/bin/env python3
"""Profile one exact fused FlashMLA-KV region after setup and warmup."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


KH_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang"
).resolve()
if Path(os.environ.get("SGLANG_ROOT", "")).resolve() != EXPECTED_SGLANG_ROOT:
    raise RuntimeError(f"SGLANG_ROOT must be {EXPECTED_SGLANG_ROOT}")
sys.path.insert(0, str(KH_ROOT))

from serving_native.runner import Runtime  # noqa: E402
from serving_native.workloads import get_workload  # noqa: E402


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite profile evidence: {output_path}")

    runtime = Runtime(get_workload(args.task))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        for _ in range(args.warmup):
            runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)

        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(f"goal04:stock:{args.task}:fused_region")
        result = None
        for _ in range(args.iterations):
            result = runtime.reference(inputs)
        torch.cuda.synchronize(runtime.device)
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        assert result is not None

        evidence = runtime.runtime_evidence(inputs)
        assert evidence is not None
        evidence.update(
            {
                "task": args.task,
                "implementation": "installed stock sglang-kernel",
                "warmup": args.warmup,
                "profiled_iterations": args.iterations,
                "output_shape": list(result.observed.shape),
                "output_dtype": str(result.observed.dtype),
                "output_checksum": float(result.observed.float().sum().item()),
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(json.dumps(evidence, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
