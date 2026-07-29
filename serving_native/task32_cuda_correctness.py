"""Correctness-only filter for Task 32 native CUDA candidates."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(os.environ["SGLANG_ROOT"]).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.contract_v2 import (
    collect_hardware_provenance,
    git_repository,
    utc_now,
)


def _fixture(
    torch: Any,
    *,
    m: int,
    kind: str,
    device: Any,
) -> tuple[Any, Any, Any]:
    generator = torch.Generator(device=device)
    generator.manual_seed(20260729 + m)
    hidden = torch.randn(
        (m, 6144),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    if kind == "random":
        logits = (
            torch.randn(
                (m, 256),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            * 0.1
        )
        bias = (
            torch.randn(
                (256,),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            * 0.02
        )
    elif kind == "ties":
        logits = torch.zeros((m, 256), dtype=torch.float32, device=device)
        bias = torch.zeros((256,), dtype=torch.float32, device=device)
    elif kind == "nonfinite":
        logits = torch.linspace(
            -8.0,
            8.0,
            256,
            dtype=torch.float32,
            device=device,
        ).repeat(m, 1)
        bias = torch.zeros((256,), dtype=torch.float32, device=device)
        logits[:, 3] = float("nan")
        logits[:, 7] = float("inf")
        logits[:, 11] = -float("inf")
        bias[13] = float("nan")
    else:
        raise ValueError(kind)
    return hidden, logits, bias


def _comparison(torch: Any, stock: tuple[Any, Any], candidate: tuple[Any, Any]):
    stock_weights, stock_ids = stock
    candidate_weights, candidate_ids = candidate
    stock_bits = stock_weights.contiguous().view(torch.int32)
    candidate_bits = candidate_weights.contiguous().view(torch.int32)
    different = stock_bits != candidate_bits
    return {
        "ids_bit_exact": bool(torch.equal(stock_ids, candidate_ids)),
        "weights_bit_exact": bool(torch.equal(stock_bits, candidate_bits)),
        "different_id_elements": int(torch.count_nonzero(stock_ids != candidate_ids)),
        "different_weight_elements": int(torch.count_nonzero(different)),
        "stock_ids_first_row": stock_ids[0].tolist(),
        "candidate_ids_first_row": candidate_ids[0].tolist(),
        "stock_weight_bits_first_row": stock_bits[0].tolist(),
        "candidate_weight_bits_first_row": candidate_bits[0].tolist(),
        "stock_all_finite": bool(torch.isfinite(stock_weights).all()),
        "candidate_all_finite": bool(torch.isfinite(candidate_weights).all()),
    }


def run() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Task 32 CUDA correctness filter requires a leased GPU")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise RuntimeError("use with_flexible_gpu.sh for Task 32 GPU work")

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)

    from sglang.jit_kernel.glm52_router_sigmoid_topk_cuda import (
        glm52_router_sigmoid_topk_cuda,
    )
    from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu

    result: dict[str, Any] = {
        "schema": "glm52_task32_cuda_correctness_v1",
        "created_utc": utc_now(),
        "timing_samples_collected": False,
        "repositories": {
            "kernel_harness": git_repository(REPO_ROOT),
            "sglang": git_repository(SGLANG_ROOT),
        },
        "hardware": collect_hardware_provenance(torch, device),
        "cases": {},
    }

    all_exact = True
    for tactic in ("C1", "C2"):
        tactic_cases: dict[str, Any] = {}
        for m in (16, 32):
            for kind in ("random", "ties", "nonfinite"):
                hidden, logits, bias = _fixture(
                    torch,
                    m=m,
                    kind=kind,
                    device=device,
                )
                stock = biased_grouped_topk_gpu(
                    hidden,
                    logits,
                    bias,
                    topk=8,
                    renormalize=True,
                    num_expert_group=1,
                    topk_group=1,
                    num_fused_shared_experts=0,
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=False,
                )
                candidate = glm52_router_sigmoid_topk_cuda(
                    logits,
                    bias,
                    tactic=tactic,
                )
                torch.cuda.synchronize()
                comparison = _comparison(torch, stock, candidate)
                exact = bool(
                    comparison["ids_bit_exact"]
                    and comparison["weights_bit_exact"]
                )
                comparison["passes"] = exact
                all_exact = all_exact and exact
                tactic_cases[f"m{m}_{kind}"] = comparison
        result["cases"][tactic] = tactic_cases

    result["all_cases_bit_exact"] = all_exact
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = run()
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["all_cases_bit_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
