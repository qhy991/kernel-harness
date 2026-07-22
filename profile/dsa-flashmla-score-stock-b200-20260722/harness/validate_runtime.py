#!/usr/bin/env python3
"""Validate FlashMLA ABI, sparse masking, stream use, and graph replay."""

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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output_path = args.output.resolve()
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite validation: {output_path}")

    runtime = Runtime(get_workload(args.task))
    torch = runtime.torch
    try:
        inputs = runtime.build_inputs()
        eager = runtime.reference(inputs).observed
        torch.cuda.synchronize(runtime.device)
        eager_snapshot = eager.clone()
        expected = (
            runtime.workload.params["batch"],
            1,
            runtime.workload.params["q_heads"],
            runtime.workload.params["v_head_dim"],
        )
        if tuple(eager.shape) != expected or eager.dtype != torch.bfloat16:
            raise AssertionError(f"output ABI mismatch: {tuple(eager.shape)} {eager.dtype}")

        invalid_mask = torch.zeros_like(inputs["indices"], dtype=torch.bool)
        invalid_mask[..., ::16] = True
        minus_one_inputs = dict(inputs)
        minus_one_inputs["indices"] = inputs["indices"].masked_fill(invalid_mask, -1)
        valid_topk = int((~invalid_mask[0, 0]).sum().item())
        valid_only = minus_one_inputs["indices"][minus_one_inputs["indices"] != -1]
        valid_only = valid_only.view(inputs["indices"].shape[0], 1, valid_topk).contiguous()
        valid_inputs = dict(inputs)
        valid_inputs["indices"] = valid_only
        valid_inputs["cache_seqlens"] = torch.full_like(inputs["cache_seqlens"], valid_topk)
        from sgl_kernel.flash_mla import get_mla_metadata

        valid_inputs["tile_scheduler_metadata"], valid_inputs["num_splits"] = get_mla_metadata(
            cache_seqlens=valid_inputs["cache_seqlens"],
            num_q_tokens_per_head_k=runtime.workload.params["q_heads"],
            num_heads_k=1,
            num_heads_q=runtime.workload.params["q_heads"],
            is_fp8_kvcache=True,
            topk=valid_topk,
        )
        masked = runtime.reference(minus_one_inputs).observed
        valid = runtime.reference(valid_inputs).observed
        torch.cuda.synchronize(runtime.device)
        torch.testing.assert_close(masked, valid, rtol=2e-2, atol=2e-2)
        invalid_max_abs = float((masked.float() - valid.float()).abs().max().item())

        stream = torch.cuda.Stream(device=runtime.device)
        with torch.cuda.stream(stream):
            stream_output = runtime.reference(inputs).observed
            stream_done = torch.cuda.Event()
            stream_done.record(stream)
        torch.cuda.current_stream(runtime.device).wait_event(stream_done)
        torch.testing.assert_close(stream_output, eager_snapshot, rtol=0.0, atol=0.0)

        side = torch.cuda.Stream(device=runtime.device)
        side.wait_stream(torch.cuda.current_stream(runtime.device))
        with torch.cuda.stream(side):
            runtime.reference(inputs)
        torch.cuda.current_stream(runtime.device).wait_stream(side)
        torch.cuda.synchronize(runtime.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = runtime.reference(inputs).observed
        graph.replay()
        torch.cuda.synchronize(runtime.device)
        replay_one = graph_output.clone()
        graph.replay()
        torch.cuda.synchronize(runtime.device)
        replay_two = graph_output.clone()
        torch.testing.assert_close(replay_one, eager_snapshot, rtol=0.0, atol=0.0)
        torch.testing.assert_close(replay_two, eager_snapshot, rtol=0.0, atol=0.0)

        # Reordering a selected set is attention-invariant. Change the actual
        # physical tokens while keeping every index inside its request span,
        # and amplify Q enough to make the replay change visible after BF16.
        params = runtime.workload.params
        inputs["q"].mul_(-32.0)
        sequence_bases = params["page_size"] + (
            torch.arange(params["batch"], device=runtime.device, dtype=torch.int64)
            * params["context"]
        )
        sequence_bases = sequence_bases.view(-1, 1, 1)
        shifted_indices = (
            (inputs["indices"].to(torch.int64) - sequence_bases + 17)
            % params["context"]
        ) + sequence_bases
        inputs["indices"].copy_(shifted_indices.to(torch.int32))
        graph.replay()
        torch.cuda.synchronize(runtime.device)
        changed_replay = graph_output.clone()
        changed_eager = runtime.reference(inputs).observed
        torch.cuda.synchronize(runtime.device)
        torch.testing.assert_close(changed_replay, changed_eager, rtol=2e-2, atol=2e-2)
        changed_max_abs = float(
            (changed_replay.float() - eager_snapshot.float()).abs().max().item()
        )
        if changed_max_abs <= 1e-3:
            raise AssertionError("mutated graph replay did not change output")

        evidence = runtime.runtime_evidence(inputs)
        assert evidence is not None
        evidence.update(
            {
                "task": args.task,
                "output_shape": list(eager.shape),
                "output_dtype": str(eager.dtype),
                "invalid_indices": {
                    "encoding": -1,
                    "masked_slots_per_request": int(invalid_mask[0, 0].sum().item()),
                    "valid_slots_per_request": valid_topk,
                    "interspersed_matches_valid_only": True,
                    "max_abs_diff": invalid_max_abs,
                },
                "nondefault_stream_matches_eager_exactly": True,
                "cuda_graph": {
                    "capture_succeeded": True,
                    "replays": 3,
                    "unchanged_replays_match_eager_exactly": True,
                    "mutated_replay_matches_mutated_eager": True,
                    "mutated_replay_change_max_abs": changed_max_abs,
                },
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
