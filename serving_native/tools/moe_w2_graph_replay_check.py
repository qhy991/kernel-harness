#!/usr/bin/env python3
"""Liveness and correctness check for local packed-MoE CUDA-graph paths.

This deliberately excludes distributed DeepEP. The production DeepEP graph
lifecycle is owned by SGLang's DecodeCudaGraphRunner and remains an external
EP8 acceptance gate.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload")
    parser.add_argument("--candidate")
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--output", required=True)
    return parser


def _assert_all_gpu_lock() -> None:
    expected = {
        8: "all4.intent.lock",
        9: "gpu0.lock",
        10: "gpu1.lock",
        11: "gpu2.lock",
        12: "gpu3.lock",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise RuntimeError(
            "graph check requires with_all_gpus_lock.sh and CUDA_VISIBLE_DEVICES=0,1,2,3"
        )
    inherited = {}
    for descriptor, basename in expected.items():
        try:
            target = os.readlink(f"/proc/self/fd/{descriptor}")
        except OSError as exc:
            raise RuntimeError(
                f"missing inherited all-GPU lock descriptor {descriptor}"
            ) from exc
        inherited[str(descriptor)] = target
        if Path(target).name != basename:
            raise RuntimeError(
                f"descriptor {descriptor} does not identify {basename}: {target}"
            )


def _poison_graph_output(value: Any, torch: Any) -> None:
    observed = value.observed if hasattr(value, "observed") else value
    if torch.is_tensor(observed):
        if not observed.dtype.is_floating_point:
            raise RuntimeError("captured graph output is not floating point")
        observed.fill_(float("nan"))
        return
    if isinstance(observed, (tuple, list)):
        for item in observed:
            _poison_graph_output(item, torch)
        return
    raise RuntimeError(f"unsupported captured graph output: {type(observed).__name__}")


def main() -> int:
    args = _parser().parse_args()
    output = Path(args.output).expanduser().resolve()
    report: dict[str, Any] = {
        "schema_version": 2,
        "check": "local_packed_moe_cuda_graph_liveness_and_correctness",
        "workload_requested": args.workload,
        "candidate_requested": args.candidate,
        "scope": "single_gpu_graph_component_not_deepep_or_ep8_acceptance",
        "replays_requested": args.replays,
        "comparison_tolerances": {"rtol": 0.02, "atol": 0.02},
        "status": "running",
        "replays": [],
        "production_boundary": (
            "Does not exercise DeepEP handles, dispatcher streams, resolved SBO "
            "overlap/signals, DecodeCudaGraphRunner, or EP8."
        ),
    }
    runtime = None

    try:
        if args.replays < 2:
            raise ValueError("--replays must be at least 2")
        _assert_all_gpu_lock()

        root = Path(__file__).resolve().parents[2]
        sibling_sglang = root.parent / "sglang"
        sglang_root = Path(
            os.environ.get("SGLANG_ROOT", sibling_sglang)
        ).expanduser().resolve()
        for path in (root, sglang_root / "python"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        # Imports below this point may initialize CUDA; lock ownership was
        # verified first.
        import torch

        from serving_native.runner import (
            Runtime,
            TaskResult,
            _candidate_result,
            _clone_observed,
            _compare,
            _correctness_snapshot,
            _load_candidate,
        )
        from serving_native.workloads import as_dict, get_workload

        workload = get_workload(args.workload)
        report["workload"] = as_dict(workload)
        report["workload_evidence_scope"] = workload.evidence_scope
        allowed = {"moe_w2_handoff", "moe_compute_region"}
        if workload.distributed or workload.family not in allowed:
            raise RuntimeError(
                "raw graph check supports only local W2 handoff/compute-region "
                "workloads; DeepEP requires the production graph adapter"
            )

        candidate_module = _load_candidate(args.candidate)
        runtime = Runtime(workload, candidate_module)

        def target():
            if candidate_module is None:
                return runtime.reference(inputs)
            return _candidate_result(candidate_module, inputs, runtime)

        inputs = runtime.build_inputs()
        if workload.family == "moe_w2_handoff":
            variant_keys = ("gateup_output",)
        else:
            variant_keys = ("activation_fp8", "activation_scale")
        variants = []
        for alternate in (False, True):
            variant = {}
            for key in variant_keys:
                source = inputs[key]
                variant[key] = (
                    source.flip(1).clone() if alternate else source.clone()
                )
            variants.append(variant)

        reference_snapshot = _correctness_snapshot(
            runtime, inputs, lambda: runtime.reference(inputs)
        )
        target_snapshot = _correctness_snapshot(runtime, inputs, target)
        _compare(reference_snapshot, target_snapshot)
        del reference_snapshot, target_snapshot

        warmup_stream = torch.cuda.Stream(device=runtime.device)
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                target()
        torch.cuda.current_stream(runtime.device).wait_stream(warmup_stream)
        torch.cuda.synchronize(runtime.device)

        graph = torch.cuda.CUDAGraph()
        previous_collect_state = runtime._collect_correctness_state
        runtime._collect_correctness_state = True
        try:
            with torch.cuda.graph(graph):
                captured = target()
        finally:
            runtime._collect_correctness_state = previous_collect_state
        torch.cuda.synchronize(runtime.device)

        oracle_by_variant: dict[int, TaskResult] = {}
        for replay_index in range(args.replays):
            variant_index = replay_index % 2
            for key, source in variants[variant_index].items():
                inputs[key].copy_(source)

            eager_oracle = _correctness_snapshot(
                runtime, inputs, lambda: runtime.reference(inputs)
            )
            repeated_variant = variant_index in oracle_by_variant
            if repeated_variant:
                _compare(oracle_by_variant[variant_index], eager_oracle)
            else:
                oracle_by_variant[variant_index] = eager_oracle

            # A no-op replay cannot inherit capture-time values and pass.
            _poison_graph_output(captured, torch)
            graph.replay()
            torch.cuda.synchronize(runtime.device)
            replay_snapshot = TaskResult(
                _clone_observed(runtime.project_correctness(captured))
            )
            _compare(eager_oracle, replay_snapshot)
            report["replays"].append(
                {
                    "index": replay_index,
                    "input_variant": variant_index,
                    "output_poisoned_before_replay": True,
                    "fresh_stock_eager_oracle": True,
                    "repeated_eager_variant_checked": repeated_variant,
                    "repeated_eager_variant_allclose": (
                        True if repeated_variant else None
                    ),
                    "correctness": "pass",
                }
            )

        if set(oracle_by_variant) != {0, 1}:
            raise RuntimeError("both alternating graph input variants were not exercised")
        try:
            _compare(oracle_by_variant[0], oracle_by_variant[1])
        except AssertionError:
            report["input_liveness"] = "pass_distinct_variants_produced_distinct_outputs"
        else:
            raise RuntimeError(
                "alternating input variants produced indistinguishable eager outputs"
            )

        report["status"] = "pass"
        report["provenance"] = runtime.capture_provenance(candidate_module)
        report["candidate_graph_checked"] = candidate_module is not None
    except BaseException as exc:
        report["status"] = "fail"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except BaseException as exc:
                report["status"] = "fail"
                report["teardown_error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
