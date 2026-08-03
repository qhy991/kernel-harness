#!/usr/bin/env python
"""Regenerate the GLM-5.2 task directories from glm52_ops.

glm52_ops is the only place an operator is defined. This tool projects it onto
the task tree, so a task directory holds nothing it could disagree with:

    task.json       operator/phase/gate only — no restated shapes or thresholds
    problem.json    the full problem definition, machine-readable; == `run.sh
                    --describe --json`. Generated, so it is a projection of
                    glm52_ops rather than a second copy that could contradict it.
    workload.jsonl  the sweep, read from glm52_ops
    candidate.py    the agent's file; NEVER overwritten if it already exists
    run.sh          the single entry point
    README.md       generated verbatim from glm52_ops.describe()

Re-run it after changing glm52_ops and the whole tree follows. Everything it
writes except candidate.py is derived, so there is no second copy to drift.

    python testbench/bin/sync_glm52_tasks.py [--check] [--force-candidate]

--check exits 1 if anything is stale instead of writing (for CI).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_HARNESS = _REPO / "testbench" / "harness"
_TASKS = _REPO / "testbench" / "tasks" / "glm52"

_spec = importlib.util.spec_from_file_location("glm52_ops", _HARNESS / "glm52_ops.py")
ops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ops)

# (directory, operator, phase). Directory names are historical — several predate
# the operator names and are referenced by the kda/* branches, so they are kept
# as-is; task.json's `operator` field carries the real mapping and the runner
# never infers it from the path.
TASKS: list[tuple[str, str, str]] = [
    ("fused_qkv_a_prefill",    "fused_qkv_a",    "prefill"),
    ("fused_qkv_a_decode",     "fused_qkv_a",    "decode"),
    ("q_b_prefill",            "q_b",            "prefill"),
    ("q_b_decode",             "q_b",            "decode"),
    ("o_proj_prefill",         "o_proj",         "prefill"),
    ("o_proj_decode",          "o_proj",         "decode"),
    ("index_q_upproj_prefill", "index_q_upproj", "prefill"),
    ("index_q_upproj_decode",  "index_q_upproj", "decode"),
    ("index_k_prefill",        "index_k",        "prefill"),
    ("index_k_proj_decode",    "index_k",        "decode"),
    ("absorbed_W_UK_prefill",  "absorbed_W_UK",  "prefill"),
    ("absorbed_W_UK_decode",   "absorbed_W_UK",  "decode"),
    ("absorbed_W_UV_prefill",  "absorbed_W_UV",  "prefill"),
    ("absorbed_W_UV_decode",   "absorbed_W_UV",  "decode"),
    ("moe_gate_proj_prefill",  "moe_gate",       "prefill"),
    ("moe_gate_proj_decode",   "moe_gate",       "decode"),
    ("moe_up_proj_prefill",    "moe_up",         "prefill"),
    ("moe_up_proj_decode",     "moe_up",         "decode"),
    ("moe_down_proj_prefill",  "moe_down",       "prefill"),
    ("moe_down_proj_decode",   "moe_down",       "decode"),
    ("dsa_prefill_attn",       "dsa_attn",       "prefill"),
    ("dsa_attn_decode",        "dsa_attn",       "decode"),
    ("index_score_prefill",    "index_score",    "prefill"),
    ("index_score_decode",     "index_score",    "decode"),
    # Production-region fusion tasks added by the 2026-07-31 campaign. These are
    # additive: the 24 leaf tasks above remain intact.
    ("norm_quant_qkv_decode",   "norm_quant_qkv",  "decode"),
    ("norm_quant_qkv_prefill",  "norm_quant_qkv",  "prefill"),
    ("norm_quant_gate_decode",  "norm_quant_gate", "decode"),
    ("norm_quant_gate_prefill", "norm_quant_gate", "prefill"),
    # Additive B300-profiled regions (2026-08-01).  Existing leaf and fusion
    # tasks remain intact; task count is intentionally not capped.
    ("indexer_q_rope_quant_decode",    "indexer_q_rope_quant",    "decode"),
    ("indexer_q_rope_quant_prefill",   "indexer_q_rope_quant",    "prefill"),
    ("indexer_k_norm_rope_store_decode",  "indexer_k_norm_rope_store", "decode"),
    ("indexer_k_norm_rope_store_prefill", "indexer_k_norm_rope_store", "prefill"),
    ("moe_swiglu_quant_decode",        "moe_swiglu_quant",        "decode"),
    ("moe_swiglu_quant_prefill",       "moe_swiglu_quant",        "prefill"),
    # Exact B300 decode contract: E=32 and physical DeepEP slab T=8192.  This is
    # intentionally separate from the older synthetic/B200 task above.
    ("moe_swiglu_quant_b300_decode",   "moe_swiglu_quant_b300",   "decode"),
    ("moe_swiglu_quant_b300_ep_skew_decode", "moe_swiglu_quant_b300_ep_skew", "decode"),
    ("moe_swiglu_quant_b300_ep_hotspot_decode", "moe_swiglu_quant_b300_ep_hotspot", "decode"),
    ("post_attn_norm_router_b300_decode", "post_attn_norm_router_b300", "decode"),
    ("router_gemm_topk_decode",        "router_gemm_topk",        "decode"),
    ("router_gemm_topk_prefill",       "router_gemm_topk",        "prefill"),
    ("router_topk_pad_mask_b300_decode", "router_topk_pad_mask_b300", "decode"),
    ("router_topk_deepep_ids_b300_decode", "router_topk_deepep_ids_b300", "decode"),
    ("moe_shared_add_norm_quant_b300_decode", "moe_shared_add_norm_quant_b300", "decode"),
    ("q_a_norm_quant_q_b_b300_decode", "q_a_norm_quant_q_b_b300", "decode"),
    ("o_proj_quant_gemm_b300_decode", "o_proj_quant_gemm_b300", "decode"),
    ("v_apply_quant_o_proj_b300_decode", "v_apply_quant_o_proj_b300", "decode"),
    ("v_apply_o_proj_megakernel_b300_decode", "v_apply_o_proj_megakernel_b300", "decode"),
]

# Files from the superseded stacks. Each was a second definition of the same
# task, and each disagreed with the others: impl.py/verify.py were the opbench
# scaffold (whose cosine-only gate accepts a no-op), solution.py + definition.json
# + reference.py were the legacy evaluate.py stack (different quant helpers,
# different backend, and it padded M).
OBSOLETE = ("impl.py", "verify.py", "solution.py", "definition.json", "reference.py")

RUN_SH = '''#!/usr/bin/env bash
# The single entry point for this task.
#
#   ./run.sh --describe          # what is this problem? (generated from glm52_ops)
#   ./run.sh --describe --json   # ...the same thing, machine-readable (== problem.json)
#   ./run.sh                 # full sweep; defaults warmup=8, repeat=10
#   ./run.sh --M {m}         # one shape
#   ./run.sh --repeat 1      # fast probe. CANNOT gate a win.
#
# To test a kernel that is NOT this directory's candidate.py — the usual case, since
# nothing should have to edit the task to be measured:
#
#   ./run.sh --candidate ~/my_kernels/o_proj.py    # any .py defining run(inputs)
#   ./run.sh --candidate ~/my_kernels/             # or a dir holding candidate.py
#
# Exit: 0 gate-eligible correct+fast · 1 no-win/probe/unstable · 2 incorrect/invalid
#       3 infrastructure, timeout, or contract error
set -euo pipefail
HERE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
TESTBENCH="$(cd "$HERE/../../.." && pwd)"
REPO="$(cd "$TESTBENCH/.." && pwd)"
PYTHON="${{KERNEL_HARNESS_PYTHON:-${{REPO}}/.venv/bin/python}}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi
TIMEOUT_SECONDS="${{KERNEL_HARNESS_TIMEOUT_SECONDS:-1800}}"
exec "$PYTHON" "$TESTBENCH/bin/supervise.py" --timeout "$TIMEOUT_SECONDS" -- \
  "$PYTHON" "$TESTBENCH/harness/evaluate_task.py" "$HERE" "$@"
'''

# Per-family default candidate: the real backend call, spelled out, so the agent
# starts from the baseline it has to beat rather than from an indirection.
_BODY = {
    "fusion_norm_quant_gemm": '''import deep_gemm
from sgl_kernel import fused_add_rmsnorm
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8


def run(inputs: dict):
    """Starting point: the production three-kernel sequence; replace to optimize.

    QKV must return normalized BF16 because GLM-5.2's DSA indexer consumes it.
    The post-attention gate site has no such side consumer and returns two tensors.
    """
    hidden, residual = inputs["hidden"], inputs["residual"]
    fused_add_rmsnorm(hidden, residual, inputs["norm_weight"], inputs["eps"])
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        hidden,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale), (inputs["w_fp8"], inputs["w_scale"]), out)
    if inputs["requires_bf16_output"]:
        return out, residual, hidden
    return out, residual
''',
    "fusion_q_a_norm_quant_gemm": '''import deep_gemm
from sgl_kernel import rmsnorm
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Preserve the non-contiguous Q-LoRA slice and its exact BF16 DSA consumer.
    q_lora = inputs["qkv_a_projection"][:, : inputs["K"]]
    normed = rmsnorm(q_lora, inputs["norm_weight"], inputs["eps"])
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        normed,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale), (inputs["w_fp8"], inputs["w_scale"]), out
    )
    return out, normed
''',
    "fusion_o_proj_quant_gemm": '''import deep_gemm
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Exact attention-output producer/consumer boundary from the B300 graph.
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        inputs["hidden"],
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims=inputs["compiled_dims"],
    )
    return out, x_fp8, x_scale
''',
    "fusion_v_apply_quant_o_proj": '''import deep_gemm
import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Starting point: the exact production BMM/layout/quant/o_proj sequence.
    hidden = torch.empty(
        (inputs["rows"], inputs["K"]),
        device=inputs["device"],
        dtype=torch.bfloat16,
    )
    torch.bmm(
        inputs["A_bf16"],
        inputs["B_bf16"],
        out=hidden.view(
            inputs["rows"], inputs["heads"], inputs["v_dim"]
        ).transpose(0, 1),
    )
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        hidden,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (x_fp8, x_scale),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
        compiled_dims=inputs["compiled_dims"],
    )
    if inputs["expose_quant_abi"]:
        return out, x_fp8, x_scale
    return (out,)
''',
    "fusion_indexer_q_rope_quant": '''from sglang.jit_kernel.dsv4 import (
    fused_q_indexer_rope_first_quant,
)


def run(inputs: dict):
    # Starting point is the already-fused production Q preparation kernel.
    return fused_q_indexer_rope_first_quant(
        inputs["q_input"],
        inputs["head_gate"],
        inputs["weight_scale"],
        inputs["cos_sin_cache"],
        inputs["positions"],
    )
''',
    "fusion_indexer_k_norm_rope_store": '''from sglang.jit_kernel.dsv32 import (
    fused_k_indexer_norm_rope_store,
)


def run(inputs: dict):
    # Preserve the production non-contiguous [:, :128] projection view and the
    # exact paged 132-byte (fp8 values + f32 scale) cache ABI.
    cache = inputs["cache"]
    fused_k_indexer_norm_rope_store(
        inputs["k_projection"][:, :128],
        cache,
        inputs["out_cache_loc"],
        inputs["norm_weight"],
        inputs["norm_bias"],
        inputs["eps"],
        inputs["cos_sin_cache"],
        inputs["positions"],
        inputs["page_size"],
    )
    return cache
''',
    "fusion_moe_swiglu_quant": '''from sglang.jit_kernel.dsv4 import (
    silu_and_mul_masked_post_quant,
)


def run(inputs: dict):
    # Production masked DeepEP activation: fused SwiGLU and packed-UE8M0 quant.
    silu_and_mul_masked_post_quant(
        inputs["gate_up"],
        inputs["down_input"],
        inputs["down_scale_storage"],
        inputs["group_size"],
        inputs["masked_m"],
        scale_ue8m0=True,
        topk=inputs["topk"],
        transposed=True,
    )
    return inputs["down_input"], inputs["down_scale_storage"].transpose(-1, -2)
''',
    "fusion_router_gemm_topk": '''from sglang.jit_kernel.dsv4 import linear_bf16_fp32
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Open production boundary: exact BF16xBF16->FP32 projection, then top-k.
    logits = linear_bf16_fp32(
        inputs["hidden"], inputs["router_weight_bf16"])
    return moe_fused_gate(
        logits,
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
''',
    "fusion_post_attn_norm_router": '''import torch

from sgl_kernel import fused_add_rmsnorm
from sglang.jit_kernel.dsv3_router_gemm import dsv3_router_gemm
from sglang.jit_kernel.dsv4 import linear_bf16_fp32
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Exact production starting point. A real candidate must beat this complete
    # overlapped region while preserving both observable BF16 tensors byte-for-byte.
    hidden, residual = inputs["hidden"], inputs["residual"]
    fused_add_rmsnorm(
        hidden, residual, inputs["norm_weight"], inputs["eps"])
    if hidden.shape[0] <= 4:
        logits = dsv3_router_gemm(
            hidden, inputs["router_weight_bf16"], out_dtype=torch.float32)
    else:
        logits = linear_bf16_fp32(hidden, inputs["router_weight_bf16"])
    topk_weights, topk_ids = moe_fused_gate(
        logits,
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
    return hidden, residual, topk_weights, topk_ids
''',
    "fusion_router_topk_pad_mask": '''from sglang.jit_kernel.dsv4 import mask_topk_ids
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Starting point: the exact production two-kernel CUDA-graph boundary.
    topk_weights, topk_ids = moe_fused_gate(
        inputs["router_logits"],
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
    mask_topk_ids(topk_ids, inputs["num_token_non_padded"])
    return topk_weights, topk_ids
''',
    "fusion_router_topk_deepep_ids": '''import torch

from sglang.jit_kernel.dsv4 import mask_topk_ids
from sglang.jit_kernel.moe_fused_gate import moe_fused_gate


def run(inputs: dict):
    # Exact producer-to-DeepEP ABI: int32 router -> mask -> int64 copy.
    topk_weights, topk_ids = moe_fused_gate(
        inputs["router_logits"],
        inputs["correction_bias"],
        inputs["topk"],
        scoring_func="sigmoid",
        renormalize=inputs["renormalize"],
        routed_scaling_factor=inputs["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=False,
    )
    mask_topk_ids(topk_ids, inputs["num_token_non_padded"])
    return topk_weights, topk_ids.to(torch.int64)
''',
    "fusion_moe_shared_add_norm_quant": '''from sgl_kernel import fused_add_rmsnorm
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def run(inputs: dict):
    # Preserve routed scaling and the stored BF16 shared+routed sum.
    shared = inputs["shared"]
    residual = inputs["residual"]
    shared.add_(inputs["routed"], alpha=inputs["routed_scale"])
    fused_add_rmsnorm(shared, residual, inputs["norm_weight"], inputs["eps"])
    x_fp8, x_scale = sglang_per_token_group_quant_fp8(
        shared,
        inputs["group_size"],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return shared, residual, x_fp8, x_scale
''',
    "gemm": '''import deep_gemm


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    out = inputs["out"]
    deep_gemm.fp8_gemm_nt(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out,
    )
    return out
''',
    "bmm": '''import torch
from sgl_kernel import bmm_fp8


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    return bmm_fp8(inputs["A_fp8"], inputs["B_fp8"],
                   inputs["A_scale"], inputs["B_scale"], torch.bfloat16)
''',
    "moe": '''import deep_gemm


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    out = inputs["out"]
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (inputs["x_fp8"], inputs["x_scale"]),
        (inputs["w_fp8"], inputs["w_scale"]),
        out, inputs["masked_m"], inputs["expected_m"],
    )
    return out
''',
    "mla": '''from sgl_kernel.flash_mla import flash_mla_sparse_fwd


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    return flash_mla_sparse_fwd(inputs["q"], inputs["kv"], inputs["indices"],
                                inputs["sm_scale"], inputs["d_v"])
''',
    "score_prefill": '''import deep_gemm


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    return deep_gemm.fp8_mqa_logits(
        inputs["q_fp8"], (inputs["k_fp8"], inputs["k_scale"]), inputs["weights"],
        inputs["ks"], inputs["ke"], clean_logits=False,
    )
''',
    "score_decode": '''import deep_gemm


def run(inputs: dict):
    # Starting point: the reference call itself — correct, speedup ~1.0. Replace it.
    return deep_gemm.fp8_paged_mqa_logits(
        inputs["q_fp8"], inputs["kv_cache_fp8"], inputs["weights"], inputs["seqlens"],
        inputs["block_tables"], inputs["schedule_metadata"], inputs["max_seq_len"],
        clean_logits=False,
    )
''',
}


def _candidate_src(op: str, phase: str, device) -> str:
    s = ops.spec(op, phase)
    fam = s["family"]
    key = (f"score_{phase}" if fam == "score" else
           f"fusion_{s['kind']}" if fam == "fusion" else fam)
    tensors = []
    try:
        ins = ops.build_inputs(op, phase, s["sweep"][0], s["S"], device, s["seed"])
        import torch
        for k, v in ins.items():
            if torch.is_tensor(v):
                tensors.append(f"    {k:<16} {str(tuple(v.shape)):<24} {v.dtype}")
    except Exception:
        pass
    table = "\n".join(tensors) or "    (run ./run.sh --describe on a GPU node for the tensor table)"
    if fam == "fusion":
        return_contract = ("Return exactly `(" + ", ".join(s["required_outputs"]) +
                           ")`; every logical output is gated.")
    else:
        return_contract = "Return the output."
    doc = f'''"""GLM-5.2 {s['label']} ({phase}) — the one file to edit for this task.

This file is the DEFAULT candidate, not the only one: `./run.sh --candidate PATH`
tests any .py defining run(inputs), from anywhere on disk, without touching the task.
Editing this file is just the convenient path.

Run `./run.sh --describe` for the full contract. The short version:

`inputs` is the frozen dict from glm52_ops.build_inputs. The very same dict feeds
the reference, so do NOT re-quantize, re-seed, or rebuild any tensor inside
run() — that would measure a different problem than the one the gate checked.

Tensors at M={s['sweep'][0]}:

{table}

{return_contract} Correctness against glm52_ops.reference on these inputs is
FlashMLA's three-layer check: matching inf/nan positions, then every element
abs_err < abs_tol OR rel_err < {s['rel_tol']:.4f}, then DeepGEMM's calc_diff
<= {s['diff_tol']:.0e}. `./run.sh --describe` prints all of it.
'''
    if s["has_output_buffer"]:
        doc += '''
The production output buffer(s) are pre-allocated and may be written in place,
but the harness poisons every observable row before calling run(). Returning a
shared buffer unwritten therefore FAILS.
'''
    doc += f'''
Baseline to beat: the call below, timed CUPTI cold-L2 on these same inputs.

    ./run.sh
"""
from __future__ import annotations

'''
    return doc + _BODY[key]


def _task_json(dirname: str, op: str, phase: str) -> str:
    s = ops.spec(op, phase)
    return json.dumps({
        "_note": ("Generated by testbench/bin/sync_glm52_tasks.py. Declares only WHICH "
                  "problem this is and how hard the bar is. Shapes, dtypes, inputs, the "
                  "reference kernel, thresholds, masks, the cost model, the peaks and the "
                  "timing protocol all live in testbench/harness/glm52_ops.py and are NOT "
                  "restated here — this file has nothing it could lie about. Run "
                  "`./run.sh --describe` for the real contract."),
        "name": dirname,
        "model": "glm52",
        "operator": op,
        "phase": phase,
        # Generated mirror of glm52_ops.spec(op, phase)["family"]. It exists only
        # so stdlib-only tools (inventory.py, selftest.py) can route without
        # importing torch. evaluate_task re-derives it and exits 3 on any
        # disagreement, so it cannot drift — unlike the fields task.json is
        # forbidden from restating, which nothing would check.
        "family": s["family"],
        "goal": (f"Optimize candidate.py for GLM-5.2 {s['label']} ({phase}). It must match "
                 f"glm52_ops.reference on every shape, and beat its latency on at least "
                 f"one shape without regressing on any. Run `./run.sh --describe` for the "
                 f"contract."),
        "entrypoint": "candidate.py",
        "runner": "testbench/harness/evaluate_task.py",
        "deployment": s.get("deployment", "B200-DP1-TP1-EP32"),
        "performance_gate": {
            "min_speedup": float(s.get("min_speedup", 1.0)),
            "basis": "conservative",
            "detail": ("a shape WINS when reference_p10 / candidate_p90 > min_speedup "
                       "and REGRESSES when reference_p90 / candidate_p10 < 1.0. The "
                       "run passes with >=1 win and 0 regressions; shapes inside the "
                       "noise band are neutral and do not veto. run() may fall back to "
                       "glm52_ops.reference on shapes it cannot win — see "
                       "`./run.sh --describe`."),
        },
        "verdict": {
            "exit_0": "correct on every shape, at least one shape wins, and no shape regresses",
            "exit_1": "correct on every shape, performance gate not met",
            "exit_2": "incorrect, incomplete sweep, or correctness did not survive timing",
            "exit_3": "infrastructure error, or task.json disagrees with glm52_ops",
            "terminal_state": {
                "COMPLETE_WIN": "exit 0; correct complete sweep with >=1 win and 0 regressions",
                "NO_WIN_WITH_EVIDENCE": "exit 1; correct complete sweep but every shape is neutral",
                "PARTIAL_OR_REGRESSED_WITH_EVIDENCE": "exit 1; correct complete sweep but at least one shape regressed",
                "INCORRECT_OR_INCOMPLETE": "exit 2; correctness failed, the sweep was incomplete, or post-timing correctness failed",
            },
        },
    }, indent=2) + "\n"


def _workload(dirname: str, op: str, phase: str) -> str:
    return "".join(
        json.dumps({"uuid": f"glm52-{dirname}-M{m}", "axes": {"M": m}},
                   separators=(",", ":")) + "\n"
        for m in ops.spec(op, phase)["sweep"])


def _readme(dirname: str, op: str, phase: str, device) -> str:
    return (f"# glm52 / {dirname}\n\n"
            "Generated by `testbench/bin/sync_glm52_tasks.py` from "
            "`testbench/harness/glm52_ops.py` — do not edit by hand; edit the module and "
            "re-run the sync. `./run.sh --describe` prints this same text live.\n\n"
            "```text\n" + ops.describe(op, phase, device=device) + "\n```\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="exit 1 if stale; write nothing")
    ap.add_argument("--force-candidate", action="store_true",
                    help="overwrite candidate.py too (DESTROYS agent work)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--only",
        action="append",
        metavar="TASK_DIR",
        help="sync/check only this task directory (repeatable)",
    )
    args = ap.parse_args()

    known_dirs = {dirname for dirname, _, _ in TASKS}
    requested = set(args.only or ())
    unknown = sorted(requested - known_dirs)
    if unknown:
        ap.error(f"unknown --only task(s): {', '.join(unknown)}")
    selected_tasks = [
        task for task in TASKS if not requested or task[0] in requested
    ]

    import torch
    device = args.device if torch.cuda.is_available() else None
    if device is None:
        print("warning: no CUDA — README tensor tables will be omitted", file=sys.stderr)

    stale, wrote, removed = [], 0, 0
    for dirname, op, phase in selected_tasks:
        d = _TASKS / dirname
        d.mkdir(parents=True, exist_ok=True)
        want = {
            "task.json": _task_json(dirname, op, phase),
            "problem.json": json.dumps(ops.problem(op, phase, device), indent=2) + "\n",
            "workload.jsonl": _workload(dirname, op, phase),
            "run.sh": RUN_SH.format(m=ops.spec(op, phase)["sweep"][0]),
            "README.md": _readme(dirname, op, phase, device),
        }
        cand = d / "candidate.py"
        if args.force_candidate or not cand.is_file():
            want["candidate.py"] = _candidate_src(op, phase, device)

        for name, text in want.items():
            p = d / name
            if p.is_file() and p.read_text() == text:
                continue
            if args.check:
                stale.append(str(p.relative_to(_REPO)))
                continue
            p.write_text(text)
            if name == "run.sh":
                p.chmod(0o755)
            wrote += 1

        for name in OBSOLETE:
            p = d / name
            if p.exists():
                if args.check:
                    stale.append(f"{p.relative_to(_REPO)} (obsolete, should be deleted)")
                else:
                    p.unlink()
                    removed += 1
        pyc = d / "__pycache__"
        if pyc.exists() and not args.check:
            shutil.rmtree(pyc)

    if args.check:
        if stale:
            print(f"STALE ({len(stale)}):")
            for s in stale:
                print(f"  {s}")
            return 1
        print(f"{len(selected_tasks)} task dirs are in sync with glm52_ops")
        return 0
    print(
        f"{len(selected_tasks)} task dirs synced: "
        f"{wrote} files written, {removed} obsolete removed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
