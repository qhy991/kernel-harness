#!/usr/bin/env python3
"""Untimed score/top-k correctness and CUDA-graph validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from serving_native.runner import (
    Runtime,
    _capture_cuda_graph,
    _clone_observed,
    _compare,
)
from serving_native.workloads import get_workload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = []
    for batch in (16, 32):
        runtime = Runtime(get_workload(f"indexer_score_decode_m{batch}"))
        try:
            inputs = runtime.build_inputs()
            reference = runtime.run_indexer_score_topk(inputs, backend="deepgemm")
            candidate = runtime.run_indexer_score_topk(inputs, backend="cutedsl")
            runtime.torch.cuda.synchronize(runtime.device)
            _compare(reference, candidate)

            reference_graph, _ = _capture_cuda_graph(
                runtime,
                lambda: runtime.run_indexer_score_topk(
                    inputs, backend="deepgemm"
                ),
            )
            candidate_graph, _ = _capture_cuda_graph(
                runtime,
                lambda: runtime.run_indexer_score_topk(inputs, backend="cutedsl"),
            )
            reference_replay = reference_graph()
            candidate_replay = candidate_graph()
            runtime.torch.cuda.synchronize(runtime.device)
            reference_snapshot = _clone_observed(reference_replay.observed)
            candidate_snapshot = _clone_observed(candidate_replay.observed)
            _compare(reference_replay, candidate_replay)

            ref_logits = reference_snapshot["logits"]
            cand_logits = candidate_snapshot["logits"]
            rows.append(
                {
                    "workload": f"indexer_score_decode_m{batch}",
                    "eager_correctness": "pass",
                    "cuda_graph_replay_correctness": "pass",
                    "max_abs_logit_diff": float(
                        (ref_logits.float() - cand_logits.float()).abs().max().item()
                    ),
                    "topk_exact": bool(
                        runtime.torch.equal(
                            reference_snapshot["topk_indices"],
                            candidate_snapshot["topk_indices"],
                        )
                    ),
                    "runtime_contract": runtime.contract(inputs),
                }
            )
        finally:
            runtime.close()

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"status": "pass", "rows": rows}, indent=2) + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
