#!/usr/bin/env python3
"""Validate candidate fallback oracle, invalid indices, and stream semantics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


RUN_ROOT = Path(__file__).resolve().parents[1]
KH_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/04-dsa_decode_score_path/sglang"
).resolve()
if Path(os.environ.get("SGLANG_ROOT", "")).resolve() != EXPECTED_SGLANG_ROOT:
    raise RuntimeError(f"SGLANG_ROOT must be {EXPECTED_SGLANG_ROOT}")
sys.path.insert(0, str(KH_ROOT))

from serving_native.runner import (  # noqa: E402
    Runtime,
    TaskResult,
    _clone_observed,
    _compare,
)
from serving_native.workloads import get_workload  # noqa: E402


TASKS = ("dsa_flashmla_kv_decode_m16", "dsa_flashmla_kv_decode_m32")


def load_candidate():
    path = RUN_ROOT / "candidate.py"
    spec = importlib.util.spec_from_file_location("goal04_page64_validate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_result(value) -> TaskResult:
    return value if isinstance(value, TaskResult) else TaskResult(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite validation: {output_path}")

    candidate = load_candidate()
    runtime = Runtime(get_workload(args.task))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        if not candidate._is_supported(inputs, runtime):
            raise RuntimeError("candidate static oracle rejected fixed target ABI")

        reference = runtime.reference(inputs)
        observed = as_result(candidate.run(inputs, runtime))
        torch.cuda.synchronize(runtime.device)
        _compare(TaskResult(_clone_observed(reference.observed)), observed)

        invalid_mask = torch.zeros_like(inputs["indices"], dtype=torch.bool)
        invalid_mask[..., ::16] = True
        invalid_inputs = dict(inputs)
        invalid_inputs["indices"] = inputs["indices"].masked_fill(invalid_mask, -1)
        invalid_reference = runtime.reference(invalid_inputs)
        invalid_candidate = as_result(candidate.run(invalid_inputs, runtime))
        torch.cuda.synchronize(runtime.device)
        _compare(TaskResult(_clone_observed(invalid_reference.observed)), invalid_candidate)

        stream = torch.cuda.Stream(device=runtime.device)
        with torch.cuda.stream(stream):
            stream_reference = runtime.reference(inputs)
            stream_candidate = as_result(candidate.run(inputs, runtime))
            done = torch.cuda.Event()
            done.record(stream)
        torch.cuda.current_stream(runtime.device).wait_event(done)
        torch.cuda.synchronize(runtime.device)
        _compare(TaskResult(_clone_observed(stream_reference.observed)), stream_candidate)

        fallback_inputs = dict(inputs)
        fallback_inputs["softmax_scale"] = 0.125
        if candidate._is_supported(fallback_inputs, runtime):
            raise AssertionError("unsupported scale did not fail closed")
        fallback_reference = runtime.reference(fallback_inputs)
        fallback_candidate = as_result(candidate.run(fallback_inputs, runtime))
        torch.cuda.synchronize(runtime.device)
        _compare(TaskResult(_clone_observed(fallback_reference.observed)), fallback_candidate)

        result = {
            "task": args.task,
            "correctness": "pass",
            "base_matches_stock": True,
            "interspersed_minus_one_matches_stock": True,
            "invalid_slots_per_request": int(invalid_mask[0, 0].sum().item()),
            "nondefault_stream_matches_stock": True,
            "unsupported_scale_falls_back_to_stock": True,
            "candidate": candidate.candidate_evidence(),
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
