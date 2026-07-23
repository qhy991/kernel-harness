#!/usr/bin/env python3
"""Diagnose indexer.wq_b differences at GEMM, query, score, and top-k levels."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


KERNEL_HARNESS_ROOT = Path(
    "/home/qinhaiyan/glm52-goal-runs/15-indexer_wq_b_decode/kernel-harness"
)
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))

os.environ["SGLANG_GLM52_OPT"] = "0"

from serving_native.runner import Runtime  # noqa: E402
from serving_native.workloads import get_workload  # noqa: E402
from testbench.harness.glm52_ops import calc_diff  # noqa: E402


def _tensor_metrics(reference, candidate) -> dict[str, Any]:
    import torch

    ref = reference.float()
    cand = candidate.float()
    abs_err = (ref - cand).abs()
    ref_norm = torch.linalg.vector_norm(ref.double())
    cand_norm = torch.linalg.vector_norm(cand.double())
    dot = (ref.double() * cand.double()).sum()
    relative = abs_err / (ref.abs() + 1e-6)
    return {
        "shape": list(reference.shape),
        "dtype": str(reference.dtype),
        "elements": reference.numel(),
        "exact_mismatch_count": int((ref != cand).sum().item()),
        "exact_mismatch_fraction": float((ref != cand).float().mean().item()),
        "allclose_rtol_2e_2_atol_2e_2": bool(
            torch.allclose(ref, cand, rtol=2e-2, atol=2e-2)
        ),
        "max_abs_error": float(abs_err.max().item()),
        "mean_abs_error": float(abs_err.mean().item()),
        "max_relative_error": float(relative.max().item()),
        "calc_diff": float(calc_diff(ref, cand)),
        "cosine": (
            float((dot / (ref_norm * cand_norm)).item())
            if ref_norm > 0 and cand_norm > 0
            else math.nan
        ),
    }


def _topk_metrics(reference_logits, candidate_logits, topk: int) -> dict[str, Any]:
    import torch

    ref_indices = torch.topk(reference_logits, topk, dim=-1).indices
    cand_indices = torch.topk(candidate_logits, topk, dim=-1).indices
    ref_sorted = torch.sort(ref_indices, dim=-1).values
    cand_sorted = torch.sort(cand_indices, dim=-1).values
    set_equal = (ref_sorted == cand_sorted).all(dim=-1)
    overlaps = []
    for ref_row, cand_row in zip(ref_sorted, cand_sorted):
        overlaps.append(
            int(torch.isin(ref_row, cand_row, assume_unique=True).sum().item())
        )
    return {
        "topk": topk,
        "rows": ref_indices.shape[0],
        "top1_equal_rows": int(
            (ref_indices[:, 0] == cand_indices[:, 0]).sum().item()
        ),
        "ordered_topk_equal_rows": int(
            (ref_indices == cand_indices).all(dim=-1).sum().item()
        ),
        "topk_set_equal_rows": int(set_equal.sum().item()),
        "overlap_min": min(overlaps),
        "overlap_mean": sum(overlaps) / len(overlaps),
        "overlap_max": max(overlaps),
        "total_changed_members": int(
            sum(topk - overlap for overlap in overlaps)
        ),
    }


def diagnose(task: str, context: int, topk: int) -> dict[str, Any]:
    import deep_gemm
    import torch

    runtime = Runtime(get_workload(task))
    try:
        inputs = runtime.build_inputs()
        region = runtime._indexer_region
        assert region is not None

        # Isolate the linear result before the fused RoPE/quant consumer.
        stock_linear = region.stock_wq(inputs["q_lora"])[0]
        candidate_linear = region.candidate_wq(inputs["q_lora"])[0]
        torch.cuda.synchronize(runtime.device)

        runtime.prepare_inputs(inputs, cache_poison=0x5A)
        reference = region.run(candidate=False)
        torch.cuda.synchronize(runtime.device)
        reference = {key: value.clone() for key, value in reference.items()}

        runtime.prepare_inputs(inputs, cache_poison=0xC3)
        candidate = region.run(candidate=True)
        torch.cuda.synchronize(runtime.device)
        candidate = {key: value.clone() for key, value in candidate.items()}

        # Exercise the exact DeepGEMM score consumer with a deterministic,
        # tie-resistant production-format K corpus. q_scale is already folded
        # into `weights` by fused_q_indexer_rope_first_quant.
        key_bf16 = torch.randn(
            (context, region.params["head_dim"]),
            device=runtime.device,
            dtype=torch.bfloat16,
            generator=runtime._generator(91),
        )
        key_fp8, key_scale = region.act_quant(
            key_bf16,
            region.params["head_dim"],
            "ue8m0",
        )
        ks = torch.zeros(
            (region.params["m"],), device=runtime.device, dtype=torch.int32
        )
        ke = torch.full_like(ks, context)
        reference_logits = deep_gemm.fp8_mqa_logits(
            reference["q_fp8"],
            (key_fp8, key_scale.squeeze(-1)),
            reference["weights"].squeeze(-1),
            ks,
            ke,
            clean_logits=False,
        )
        candidate_logits = deep_gemm.fp8_mqa_logits(
            candidate["q_fp8"],
            (key_fp8, key_scale.squeeze(-1)),
            candidate["weights"].squeeze(-1),
            ks,
            ke,
            clean_logits=False,
        )
        torch.cuda.synchronize(runtime.device)

        return {
            "task": task,
            "production_consumer": "deep_gemm.fp8_mqa_logits",
            "context": context,
            "metrics": {
                "linear_bf16": _tensor_metrics(
                    stock_linear, candidate_linear
                ),
                "query_fp8_after_rope_quant": _tensor_metrics(
                    reference["q_fp8"], candidate["q_fp8"]
                ),
                "head_weights_with_q_scale": _tensor_metrics(
                    reference["weights"], candidate["weights"]
                ),
                "index_k_cache_bytes": _tensor_metrics(
                    reference["index_k_cache_written"],
                    candidate["index_k_cache_written"],
                ),
                "index_k_scale_bytes": _tensor_metrics(
                    reference["index_k_scale_written"],
                    candidate["index_k_scale_written"],
                ),
                "index_logits_fp32": _tensor_metrics(
                    reference_logits, candidate_logits
                ),
                "topk": _topk_metrics(
                    reference_logits, candidate_logits, topk
                ),
            },
            "strict_region_gate": {
                "rtol": 2e-2,
                "atol": 2e-2,
                "passed": bool(
                    torch.allclose(
                        reference["q_fp8"].float(),
                        candidate["q_fp8"].float(),
                        rtol=2e-2,
                        atol=2e-2,
                    )
                ),
            },
        }
    finally:
        runtime.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        default=(
            "indexer_fused_prepare_store_fp8_decode_m16_eager_dual_stream"
        ),
    )
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--topk", type=int, default=2048)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0 < args.topk <= args.context:
        parser.error("--topk must be in [1, context]")

    payload = diagnose(args.task, args.context, args.topk)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    print(rendered, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
