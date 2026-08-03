"""GLM-5.2 operator definitions — the single source of truth for leaf ops and regions.

One file owns everything a task needs, so a task directory carries no definition
of its own and cannot drift from what actually runs:

    spec(op, phase)                     -> the full contract (shapes, thresholds, cost)
    build_inputs(op, phase, M, S, ...)  -> the frozen input dict (seeded, quantized once)
    reference(op, phase, inputs)        -> the baseline kernel == the correctness oracle
    poison(inputs)                      -> destroy the reference's answer before the candidate
    compare(ref, cand, op, phase, ins)  -> every metric plus a decided pass/reason
    calc_diff(x, y)                     -> deep_gemm.testing.numeric.calc_diff, verbatim
    cost(op, phase, M, S)               -> (flops, bytes_hbm, compute_dtype)
    reward(latency_ms, *cost)           -> bound-aware roofline utilisation
    problem(op, phase, device)          -> the whole problem definition as a dict
    describe(op, phase, device)         -> problem() rendered as text

Provenance
----------
Merged from opbench (PR1) and rewardbench (PR2), which were compared op-by-op.
Three of the five families are identical in both: gemm (same quant helpers, same
tensors, same backend), bmm (byte-identical per-tensor quant math), and mla
(identical q/kv/indices construction). The remaining two differ, and neither PR
is right about both:

  * moe   -> PR2 is right. PR1 sizes the per-expert slab as
             round128(ceil(total_m/E)) with no guard on the actual histogram, so
             every prefill shape overflows (max bin 1055 vs 1024 at M=1024, 2096
             vs 2048, 4198 vs 4096). deep_gemm's masked kernel then indexes past
             each expert's slab into its neighbour's rows: no crash, no NaN,
             finite garbage — and compare's `out[e, :masked_m[e]]` slice gets
             silently clamped back, so nothing anywhere reports an error. PR2's
             `max(..., max(counts))` guard is adopted here.
  * score -> PR1 is right. fp8_mqa_logits takes no separate q scale; real sglang
             (dsa_indexer.py) folds the per-token q_scale and the index
             softmax_scale into `weights` before calling. PR2 omits that fold, so
             its logits are off by a per-token factor — it has no correctness
             gate, so it never noticed. PR1's fold is adopted here.

Cost model and peaks for the original leaf tasks follow PR2 (verified bit-exact
against rewardbench across all 12 ops x 5 shapes): its byte model additionally counts the fp8 scale
side-bands and the MLA index buffer that PR1 omits (+0.00%..+5.19%). Peaks are
HBM 8.0e12 / FP8 4.5e15 / BF16 2.25e15 — PR2 and testbench/harness/profile.py
agree on 8.0e12; opbench/mfu.py's 7.7e12 is the lone outlier.

Baseline caveat
---------------
For the original GEMM leaf tasks, `reference` is deep_gemm's native
f32-blockwise-scale path, NOT SGLang's production dispatch. SGLang runs
deepgemm_w8a8_block_fp8_linear_with_fallback
(fp8_utils.py:740), which hands int32-PACKED ue8m0 scales of shape
(N, K//block_k//4) to w8a8_block_fp8_matmul_deepgemm. Both land in deep_gemm;
only the scale representation differs. Measured on B200 (CUPTI cold-L2
device-kernel median), o_proj decode: production 33.1us vs this 53.3us at M=16 —
production is ~1.6x FASTER. A candidate that merely reproduces SGLang's
production call therefore scores a ~1.6x "win" here having improved nothing.
Kept deliberately: PR1 and PR2 agree on this definition and it is the frozen,
verified standard. Read sub-1.6x leaf speedups with that in mind. The
`norm_quant_*` fusion-region references are the exception: they use production
packed UE8M0 scales and the site-specific observable outputs, so this null line
does not apply to them.
"""
from __future__ import annotations

import math
import random

import torch
import deep_gemm
from sgl_kernel import bmm_fp8
from sgl_kernel.flash_mla import flash_mla_sparse_fwd
from deep_gemm.utils.layout import get_mn_major_tma_aligned_tensor
from deep_gemm.utils.math import (
    per_token_cast_to_fp8 as _dg_per_token_cast,
    per_block_cast_to_fp8 as _dg_per_block_cast,
)

# ── model constants (GLM-5.2) — identical in PR1 and PR2 (9/9 verified) ──
HIDDEN_SIZE = 6144
Q_LORA_RANK = 2048
KV_LORA_RANK = 512
QK_NOPE_HEAD_DIM = 192
QK_HEAD_DIM = 256
V_HEAD_DIM = 256
NUM_HEADS = 64
D_QK = 576
D_V = 512
TOPK = 2048
INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
MOE_INTERMEDIATE_SIZE = 2048
N_EXPERT = 8              # single-GPU shard (EP32)
EXPERTS_PER_TOK = 8
ROUTER_EXPERTS = 256
ROUTER_TOPK = 8
ROUTED_SCALING_FACTOR = 2.5
FUSED_QKV_A_OUT = 2624
BLOCK_SIZE_KV = 64
HEAD_DIM_WITH_SF = 132    # 128 fp8 bytes + 4-byte inline f32 scale
INDEXER_ROPE_DIM = 64
INDEXER_K_PROJ_DIM = INDEX_HEAD_DIM + INDEX_N_HEADS  # fused wk + head-gate projection

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0
DEFAULT_S = 65536
DEFAULT_SEED = 0
DEFAULT_SWEEP = {"prefill": (1024, 2048, 4096), "decode": (16, 32)}

# ── roofline peaks (PR2 + testbench/harness/profile.py) ──
FP8_B, BF16_B, F32_B = 1, 2, 4
HBM_BYTES_PER_S = 8.0e12
PEAK_FLOPS = {"fp8": 4.5e15, "bf16": 2.25e15}
PEAKS = {
    "gpu": "NVIDIA B200",
    "hbm_bytes_per_s": HBM_BYTES_PER_S,
    "peak_flops_fp8": PEAK_FLOPS["fp8"],
    "peak_flops_bf16": PEAK_FLOPS["bf16"],
    "source": "rewardbench (PR2) + testbench/harness/profile.py; opbench/mfu.py's 7.7e12 not used",
}
B300_PEAKS = {
    "gpu": "NVIDIA B300 Blackwell Ultra SXM",
    "hbm_bytes_per_s": 8.0e12,
    "peak_flops_fp8": 4.5e15,
    "peak_flops_bf16": 2.25e15,
    "source": (
        "conservative dense per-GPU campaign ceilings; NVIDIA DGX B300 reports "
        "72 PFLOPS FP8 across 8 GPUs and NVIDIA GB300 NVL72 reports 576 TB/s HBM "
        "across 72 GPUs. Scalar activation promotion is decided by paired speedup, "
        "not tensor-core MFU."
    ),
}

# ── operator tables ──
GEMM_OPS = {
    "fused_qkv_a":    dict(K=HIDDEN_SIZE, N=FUSED_QKV_A_OUT,        rows="M"),
    "q_b":            dict(K=Q_LORA_RANK, N=NUM_HEADS * QK_HEAD_DIM, rows="M"),
    "o_proj":         dict(K=NUM_HEADS * V_HEAD_DIM, N=HIDDEN_SIZE,  rows="M"),
    "index_q_upproj": dict(K=Q_LORA_RANK, N=INDEX_N_HEADS * INDEX_HEAD_DIM, rows="M"),
    # index_k projects every KV token, so prefill drives it with S, not M: all three
    # prefill shapes collapse to one [65536, 6144] x [6144, 128] GEMM. Intended, and
    # identical in PR1 (rows="S_or_M") and PR2 (C.gemm_fp8_cost(a["S"], H, IHD)).
    "index_k":        dict(K=HIDDEN_SIZE, N=INDEX_HEAD_DIM,          rows="S_or_M"),
}
BMM_OPS = {
    "absorbed_W_UK": dict(K=QK_NOPE_HEAD_DIM, N=KV_LORA_RANK),
    "absorbed_W_UV": dict(K=KV_LORA_RANK,     N=V_HEAD_DIM),
}
MOE_OPS = {
    "moe_gate": dict(K=HIDDEN_SIZE,           N=MOE_INTERMEDIATE_SIZE),
    "moe_up":   dict(K=HIDDEN_SIZE,           N=MOE_INTERMEDIATE_SIZE),
    "moe_down": dict(K=MOE_INTERMEDIATE_SIZE, N=HIDDEN_SIZE),
}
MLA_OPS = ("dsa_attn",)
SCORE_OPS = ("index_score",)
RMS_EPS = 1e-5
QUANT_GROUP = 128

# Fusion tasks model a production REGION rather than an isolated leaf:
# residual-add + RMSNorm + per-token-group FP8 quant + the consuming GEMM.
# Region-level measurement makes intermediate activation spills and launch
# overhead visible, instead of awarding a fast leaf whose end-to-end impact is
# later hidden by the surrounding kernels.
FUSION_OPS = {
    # The input-layernorm/QKV seam also feeds GLM-5.2's DSA indexer. Production
    # therefore needs the normalized BF16 activation as a third observable output.
    "norm_quant_qkv": dict(
        kind="norm_quant_gemm",
        K=HIDDEN_SIZE,
        N=FUSED_QKV_A_OUT,
        requires_bf16_output=True,
        required_outputs=("out", "residual", "normed_bf16"),
        output_kind="fusion_tuple",
        has_output_buffer=True,
        production_site="input_layernorm/QKV-A + DSA indexer",
        backend=("sgl_kernel.fused_add_rmsnorm -> production packed-UE8M0 "
                 "per-token quant -> deep_gemm.fp8_gemm_nt"),
    ),
    # The post-attention/MoE-gate seam has no BF16 side consumer, so the
    # normalized activation may remain internal to a genuinely fused candidate.
    "norm_quant_gate": dict(
        kind="norm_quant_gemm",
        K=HIDDEN_SIZE,
        N=MOE_INTERMEDIATE_SIZE,
        requires_bf16_output=False,
        required_outputs=("out", "residual"),
        output_kind="fusion_tuple",
        has_output_buffer=True,
        production_site="post_attention_layernorm/MoE gate",
        backend=("sgl_kernel.fused_add_rmsnorm -> production packed-UE8M0 "
                 "per-token quant -> deep_gemm.fp8_gemm_nt"),
    ),
    # The Q-LoRA activation is a non-contiguous [:, :2048] view of the fused
    # 2624-wide QKV-A projection. Production normalizes it once, materializes
    # BF16 for the DSA indexer, quantizes it, then launches q_b DeepGEMM.
    "q_a_norm_quant_q_b_b300": dict(
        kind="q_a_norm_quant_gemm",
        K=Q_LORA_RANK,
        input_stride=FUSED_QKV_A_OUT,
        N=NUM_HEADS * QK_HEAD_DIM,
        group=QUANT_GROUP,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode Q-LoRA boundary",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("out", "normed_bf16"),
        output_kind="q_a_norm_quant_tuple",
        has_output_buffer=True,
        production_site=("strided QKV-A q_lora view -> q_a RMSNorm -> packed "
                         "FP8 quant -> q_b projection + BF16 DSA branch"),
        backend=("sgl_kernel.rmsnorm -> production packed-UE8M0 per-token "
                 "quant -> deep_gemm.fp8_gemm_nt"),
    ),
    # Exact attention-output consumer seam from the B300 decode trace.  The
    # FlashMLA V-apply BMM materializes BF16 [M,64,256], production flattens it
    # to [M,16384], group-quantizes it, then runs the fixed-N/K o_proj GEMM.
    # Keep the packed activation outputs observable: a candidate cannot win by
    # silently switching the downstream GEMM to a different scale ABI.
    "o_proj_quant_gemm_b300": dict(
        kind="o_proj_quant_gemm",
        K=NUM_HEADS * V_HEAD_DIM,
        N=HIDDEN_SIZE,
        group=QUANT_GROUP,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode attention output boundary",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("out", "x_fp8", "packed_ue8m0_scale"),
        output_kind="quant_gemm_tuple",
        has_output_buffer=True,
        production_site=("FlashMLA V-apply BF16 [M,64,256] -> flatten [M,16384] "
                         "-> packed FP8 quant -> o_proj"),
        backend=("production packed-UE8M0 per-token quant -> "
                 "deep_gemm.fp8_gemm_nt(compiled_dims='nk')"),
    ),
    # The preceding task begins after V-apply has already materialized BF16, so
    # it cannot reward eliminating that tensor. This contract starts at the
    # native BF16 BMM inputs and includes the same o_proj consumer. Production's
    # out= view already writes batch-major flattened storage; there is no layout
    # copy node. Packed outputs remain observable for exact drop-in validation.
    "v_apply_quant_o_proj_b300": dict(
        kind="v_apply_quant_o_proj",
        heads=NUM_HEADS,
        bmm_k=KV_LORA_RANK,
        v_dim=V_HEAD_DIM,
        K=NUM_HEADS * V_HEAD_DIM,
        N=HIDDEN_SIZE,
        group=QUANT_GROUP,
        expose_quant_abi=True,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode V-apply/o_proj boundary",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("out", "x_fp8", "packed_ue8m0_scale"),
        output_kind="quant_gemm_tuple",
        has_output_buffer=True,
        production_site=("BF16 V-apply BMM with batch-major out= view -> "
                         "packed group128 quant -> o_proj"),
        backend=("torch.bmm(out=batch-major view) -> packed-UE8M0 "
                 "per-token quant -> deep_gemm.fp8_gemm_nt(compiled_dims='nk')"),
    ),
    # A second, deliberately less restrictive contract over the same real
    # region exposes only the production-visible o_proj result.  It lets a future
    # CUTLASS/nvjet megakernel keep the quantized activation entirely on chip;
    # the exact-ABI sibling above remains the debugging and drop-in gate.
    "v_apply_o_proj_megakernel_b300": dict(
        kind="v_apply_quant_o_proj",
        heads=NUM_HEADS,
        bmm_k=KV_LORA_RANK,
        v_dim=V_HEAD_DIM,
        K=NUM_HEADS * V_HEAD_DIM,
        N=HIDDEN_SIZE,
        group=QUANT_GROUP,
        expose_quant_abi=False,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode V-apply/o_proj megakernel",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("out",),
        output_kind="fusion_tuple",
        has_output_buffer=True,
        production_site=("BF16 V-apply BMM -> quantization -> o_proj, with no "
                         "mandatory intermediate activation ABI"),
        backend=("torch.bmm(out=batch-major view) -> packed-UE8M0 "
                 "per-token quant -> deep_gemm.fp8_gemm_nt(compiled_dims='nk')"),
    ),
    # These three are already fused in the profiled SGLang path, but were absent
    # from Kernel Harness.  Making them first-class tasks gives an agent the exact
    # production fused baseline to beat instead of rewarding a decomposition.
    "indexer_q_rope_quant": dict(
        kind="indexer_q_rope_quant",
        heads=INDEX_N_HEADS,
        head_dim=INDEX_HEAD_DIM,
        rope_dim=INDEXER_ROPE_DIM,
        required_outputs=("q_fp8", "head_gate_with_q_scale"),
        output_kind="fusion_tuple",
        has_output_buffer=False,
        production_site="DSA indexer Q RoPE + per-head FP8 quant + head-gate scale",
        backend="sglang.jit_kernel.dsv4.fused_q_indexer_rope_first_quant",
    ),
    "indexer_k_norm_rope_store": dict(
        kind="indexer_k_norm_rope_store",
        head_dim=INDEX_HEAD_DIM,
        rope_dim=INDEXER_ROPE_DIM,
        page_size=BLOCK_SIZE_KV,
        required_outputs=("updated_paged_index_k_cache",),
        output_kind="index_cache",
        has_output_buffer=True,
        production_site="DSA indexer K LayerNorm + RoPE + FP8 paged-cache store",
        backend="sglang.jit_kernel.dsv32.fused_k_indexer_norm_rope_store",
    ),
    "moe_swiglu_quant": dict(
        kind="moe_swiglu_quant",
        E=N_EXPERT,
        intermediate=MOE_INTERMEDIATE_SIZE,
        group=QUANT_GROUP,
        topk=EXPERTS_PER_TOK,
        required_outputs=("down_input_fp8", "packed_ue8m0_scale"),
        output_kind="masked_quant",
        has_output_buffer=True,
        production_site="DeepEP masked W13 output -> SwiGLU -> packed-UE8M0 FP8 W2 input",
        backend="sglang.jit_kernel.dsv4.silu_and_mul_masked_post_quant",
    ),
    # Do not fold this into the synthetic/B200 task above.  The production B300
    # trace has a physically much larger DeepEP slab.  This first task preserves
    # the historical source-balanced proxy; the additive tasks below model the
    # destination-rank skew that source M*topk cannot bound.
    "moe_swiglu_quant_b300": dict(
        kind="moe_swiglu_quant",
        E=32,
        intermediate=MOE_INTERMEDIATE_SIZE,
        group=QUANT_GROUP,
        topk=EXPERTS_PER_TOK,
        expert_slab=8192,
        ep_size=8,
        route_profile="source_balanced_proxy",
        route_total_ratio=(1, 1),
        route_distribution="multinomial",
        # The paired B300 trace observes steady-state M16 plus one DP0 tail
        # iteration that contracts to M1.  The intervening values are the
        # server's real CUDA-graph buckets and share the identical physical ABI.
        sweep=(1, 2, 4, 8, 12, 16, 32),
        S=32768,
        deployment="B300 TP8/DP8/EP8, DeepEP AUTO decode-low-latency",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("down_input_fp8", "packed_ue8m0_scale"),
        output_kind="masked_quant",
        has_output_buffer=True,
        production_site=(
            "B300 DeepEP-LL masked W13 [32,8192,4096] -> SwiGLU -> "
            "packed-UE8M0 FP8 W2 input"
        ),
        backend="sglang.jit_kernel.dsv4.silu_and_mul_masked_post_quant",
    ),
    # Same ABI and host graph buckets, but M=16 produces 143 received rows: the
    # largest destination total captured by the route-normalized EP8 diagnostic.
    # A candidate that treats the 128-CTA pool as a correctness bound fails this
    # task even when it passed the source-balanced proxy above.
    "moe_swiglu_quant_b300_ep_skew": dict(
        kind="moe_swiglu_quant",
        E=32,
        intermediate=MOE_INTERMEDIATE_SIZE,
        group=QUANT_GROUP,
        topk=EXPERTS_PER_TOK,
        expert_slab=8192,
        ep_size=8,
        route_profile="observed_destination_skew",
        route_total_ratio=(143, 128),
        route_distribution="multinomial",
        sweep=(1, 2, 4, 8, 12, 16, 32),
        S=32768,
        deployment="B300 TP8/DP8/EP8, observed destination-rank route skew",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("down_input_fp8", "packed_ue8m0_scale"),
        output_kind="masked_quant",
        has_output_buffer=True,
        production_site=(
            "B300 DeepEP-LL destination-rank masked W13 [32,8192,4096] -> "
            "SwiGLU -> packed-UE8M0 FP8 W2 input"
        ),
        backend="sglang.jit_kernel.dsv4.silu_and_mul_masked_post_quant",
    ),
    # Correctness stress: all assignments from EP8 land on one local expert.
    # The physical CTA pool remains M*topk while valid work is 8*M*topk.
    "moe_swiglu_quant_b300_ep_hotspot": dict(
        kind="moe_swiglu_quant",
        E=32,
        intermediate=MOE_INTERMEDIATE_SIZE,
        group=QUANT_GROUP,
        topk=EXPERTS_PER_TOK,
        expert_slab=8192,
        ep_size=8,
        route_profile="ep8_single_expert_hotspot",
        route_total_ratio=(8, 1),
        route_distribution="single_expert",
        sweep=(1, 2, 4, 8, 12, 16, 32),
        S=32768,
        deployment="B300 TP8/DP8/EP8, route-completeness stress",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("down_input_fp8", "packed_ue8m0_scale"),
        output_kind="masked_quant",
        has_output_buffer=True,
        production_site=(
            "B300 DeepEP-LL worst destination hotspot [32,8192,4096] -> "
            "SwiGLU -> packed-UE8M0 FP8 W2 input"
        ),
        backend="sglang.jit_kernel.dsv4.silu_and_mul_masked_post_quant",
    ),
    # Exact source-proven sparse-layer compute chain immediately after attention.
    # The normalized BF16 activation is not router-private: shared and routed
    # expert paths consume it too, so a megakernel must still materialize it.
    # Residual and normalized BF16 are byte-exact to reject BF16-accumulation
    # shortcuts that move the RMS reduction across an intermediate round.
    "post_attn_norm_router_b300": dict(
        kind="post_attn_norm_router",
        K=HIDDEN_SIZE,
        experts=ROUTER_EXPERTS,
        topk=ROUTER_TOPK,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode post-attention MoE entry",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        timing_mode="cuda_graph",
        min_speedup=1.03,
        required_outputs=(
            "normed_bf16", "residual", "topk_weights", "topk_ids"
        ),
        output_kind="norm_router_tuple",
        has_output_buffer=False,
        production_site=("attention o_proj -> post_attention_layernorm -> "
                         "router projection/reduction/top-k"),
        backend=("sgl_kernel.fused_add_rmsnorm -> "
                 "dsv3_router_gemm(M<=4)/dsv4.linear_bf16_fp32(M>4) -> "
                 "sglang.jit_kernel.moe_fused_gate"),
    ),
    # B300 exposes this as two repeated kernels: router_gemm_kernel followed by
    # _router_triton_kernel.  Unlike the entries above, this is a still-open
    # epilogue/consumer fusion boundary rather than an already-fused leaf.
    "router_gemm_topk": dict(
        kind="router_gemm_topk",
        K=HIDDEN_SIZE,
        experts=ROUTER_EXPERTS,
        topk=ROUTER_TOPK,
        required_outputs=("topk_weights", "topk_ids"),
        output_kind="fusion_tuple",
        has_output_buffer=False,
        production_site="GLM MoE FP32 router projection -> sigmoid/correction/top-k",
        backend=("sglang.jit_kernel.dsv4.linear_bf16_fp32 -> "
                 "sglang.jit_kernel.moe_fused_gate"),
    ),
    # Exact B300 CUDA-graph consumer boundary after router top-k.  The live
    # request count is a device scalar and may be smaller than the captured M;
    # production currently launches a second kernel even when all M rows live.
    "router_topk_pad_mask_b300": dict(
        kind="router_topk_pad_mask",
        experts=ROUTER_EXPERTS,
        topk=ROUTER_TOPK,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode CUDA graph",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("topk_weights", "masked_topk_ids"),
        output_kind="fusion_tuple",
        has_output_buffer=False,
        production_site="GLM MoE fused router -> CUDA-graph padded-row ID mask",
        backend="sglang.jit_kernel.moe_fused_gate -> sglang.jit_kernel.dsv4.mask_topk_ids",
    ),
    # Exact producer-to-communication ABI: DeepEP LL immediately casts the
    # masked int32 router IDs to int64 before dispatch. A candidate may write
    # the final masked int64 tensor directly from the router store.
    "router_topk_deepep_ids_b300": dict(
        kind="router_topk_deepep_ids",
        experts=ROUTER_EXPERTS,
        topk=ROUTER_TOPK,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, DeepEP fixed-KV decode CUDA graph",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("topk_weights", "masked_topk_ids_int64"),
        output_kind="fusion_tuple",
        has_output_buffer=False,
        production_site=("GLM MoE fused router -> padded-ID mask -> "
                         "DeepEP int64-ID conversion"),
        backend=("sglang.jit_kernel.moe_fused_gate -> mask_topk_ids -> "
                 "Tensor.to(torch.int64)"),
    ),
    # Source-proven inter-layer chain after DeepEP combine. Production first
    # rounds shared+routed*2.5 through a BF16 in-place add, then the next layer
    # runs fused residual-add+RMSNorm and packed-UE8M0 group quant. A megakernel
    # must retain that routed scaling and first observable BF16 round while
    # emitting every next consumer ABI, including normalized BF16 for DSA.
    "moe_shared_add_norm_quant_b300": dict(
        kind="moe_shared_add_norm_quant",
        hidden=HIDDEN_SIZE,
        group=QUANT_GROUP,
        routed_scale=2.5,
        sweep=(1, 2, 4, 8, 12, 16),
        S=32768,
        deployment="B300 TP8/DP8/EP8, fixed-KV decode inter-layer MoE boundary",
        required_compute_capability=(10, 3),
        peaks=B300_PEAKS,
        required_outputs=("normed_bf16", "residual", "x_fp8", "packed_ue8m0_scale"),
        output_kind="norm_quant_tuple",
        has_output_buffer=False,
        production_site=("DeepEP combine/shared expert join -> next-layer input "
                         "RMSNorm -> FP8 projection ABI"),
        backend=("torch BF16 add_ -> sgl_kernel.fused_add_rmsnorm -> production "
                 "packed-UE8M0 per-token group quant"),
    ),
}

ALL_OPS = (list(GEMM_OPS) + list(BMM_OPS) + list(MOE_OPS) + list(MLA_OPS)
           + list(SCORE_OPS) + list(FUSION_OPS))

BACKEND = {
    "gemm":  "deep_gemm.fp8_gemm_nt",
    "bmm":   "sgl_kernel.bmm_fp8",
    "moe":   "deep_gemm.fp8_m_grouped_gemm_nt_masked",
    "mla":   "sgl_kernel.flash_mla.flash_mla_sparse_fwd",
    "score": "deep_gemm.fp8_mqa_logits / fp8_paged_mqa_logits",
    "fusion": ("sgl_kernel.fused_add_rmsnorm -> "
               "sglang_per_token_group_quant_fp8(ue8m0) -> deep_gemm.fp8_gemm_nt"),
}

def transform_scale_ue8m0(sf, mn: int):
    """Apply SGLang's production load-time packed-UE8M0 scale transform.

    Kept lazy so importing this module for a non-fusion task does not import the
    full SGLang quantization stack.
    """
    from sglang.srt.layers.quantization.fp8_utils import (
        transform_scale_ue8m0 as _transform)
    return _transform(sf, mn=mn)

_LABEL = {
    "fused_qkv_a": "Fused QKV-A Projection", "q_b": "Q-B Projection",
    "o_proj": "Attention O Projection", "index_q_upproj": "Indexer Q Up-Projection",
    "index_k": "Indexer K Projection", "absorbed_W_UK": "Absorbed W_UK BMM",
    "absorbed_W_UV": "Absorbed W_UV BMM", "moe_gate": "MoE Gate Projection",
    "moe_up": "MoE Up Projection", "moe_down": "MoE Down Projection",
    "dsa_attn": "DSA Sparse Attention", "index_score": "Indexer Score (MQA logits)",
    "norm_quant_qkv": "Residual+RMSNorm+FP8Quant -> QKV-A Projection (fusion region)",
    "norm_quant_gate": "Residual+RMSNorm+FP8Quant -> MoE Gate Projection (fusion region)",
    "indexer_q_rope_quant": "DSA Indexer Q RoPE+Quant+Head-Gate Scale (fused region)",
    "indexer_k_norm_rope_store": "DSA Indexer K Norm+RoPE+Paged-Cache Store (fused region)",
    "moe_swiglu_quant": "Masked MoE SwiGLU+Packed-UE8M0 Quant (fused region)",
    "moe_swiglu_quant_b300": "B300 Masked MoE SwiGLU+Packed-UE8M0 Quant (T=8192)",
    "moe_swiglu_quant_b300_ep_skew": "B300 Masked MoE SwiGLU Quant (observed EP receive skew)",
    "moe_swiglu_quant_b300_ep_hotspot": "B300 Masked MoE SwiGLU Quant (EP8 hotspot stress)",
    "post_attn_norm_router_b300": "B300 Post-Attention Add+RMSNorm -> Router+Top-K (megakernel region)",
    "router_gemm_topk": "MoE Router GEMM+Sigmoid/Correction/Top-K (fusion region)",
    "router_topk_pad_mask_b300": "B300 MoE Router Top-K+Padded-ID Mask (fusion region)",
    "router_topk_deepep_ids_b300": "B300 Router Top-K+Mask+DeepEP Int64 IDs (fusion region)",
    "moe_shared_add_norm_quant_b300": "B300 Shared+Routed Add+Next RMSNorm+Quant (megakernel region)",
    "q_a_norm_quant_q_b_b300": "B300 Q-A RMSNorm+Quant -> Q-B Projection (fusion region)",
    "o_proj_quant_gemm_b300": "B300 Attention Output Quant -> O Projection (fusion region)",
    "v_apply_quant_o_proj_b300": "B300 V-Apply BMM+Quant -> O Projection (exact fusion region)",
    "v_apply_o_proj_megakernel_b300": "B300 V-Apply BMM -> O Projection (megakernel region)",
}


def family(op: str) -> str:
    if op in GEMM_OPS:  return "gemm"
    if op in BMM_OPS:   return "bmm"
    if op in MOE_OPS:   return "moe"
    if op in MLA_OPS:   return "mla"
    if op in SCORE_OPS: return "score"
    if op in FUSION_OPS: return "fusion"
    raise KeyError(f"unknown op {op!r}; known: {', '.join(ALL_OPS)}")


def infer_phase(M: int) -> str:
    return "prefill" if M >= 1024 else "decode"


def _round128(x: int) -> int:
    return ((x + 127) // 128) * 128


# ── correctness tolerances ───────────────────────────────────────────────────
# Structure and values come from upstream, not from us.
#
# DIFF_TOL — the aggregate gate. calc_diff is *literally the same function* in
#   deep_gemm.testing.numeric.calc_diff and FlashMLA's kernelkit get_cos_diff.
#   5e-6 is FlashMLA's own cos_diff_tol for sparse-MLA decode output, i.e. direct
#   provenance for this exact kernel family. It leaves ~3 orders of headroom over
#   what a legitimate independent implementation actually produces here (measured
#   4.5e-9 for o_proj: dequantize fp8 -> f32 -> torch.matmul -> bf16).
#   DeepGEMM's own 1e-3 is NOT used: that budget exists to absorb fp8-vs-bf16
#   quantization error, and we have none — candidate and reference consume the
#   same fp8 bytes, so the only divergence left is accumulation order.
#
# REL_TOL — FlashMLA's 2.01/128. bf16 carries 8 mantissa bits, so its relative
#   ulp is 2^-8; the legitimate implementation above needs >= 7.8125e-3 (= 2^-7,
#   exactly two ulps), leaving 2x. Being dtype-derived, it ports across ops.
#
# ABS_TOL_FACTOR — abs_tol CANNOT be a constant. Output magnitude spans seven
#   orders across these 12 ops (|ref|max: dsa_attn 0.285, o_proj 564,
#   index_score 1.5e7 in f32), because build_inputs draws weights from a plain
#   randn with no 1/sqrt(K) scaling. FlashMLA's fixed 1e-3 is calibrated for O(1)
#   attention output and would forgive nothing at o_proj's scale. So abs_tol is
#   derived per shape from the reference itself: abs_tol = factor * |ref|.max().
#   Its only job is to forgive near-zero elements whose relative error explodes
#   (measured: exactly 1 element of 98304 needs it, at abs_err 4.6e-5), and
#   1e-4 * 564 = 0.056 covers that with three orders to spare.
DIFF_TOL = 5e-6
REL_TOL = 2.01 / 128
ABS_TOL_FACTOR = 1e-4
NEAR_ZERO_FLOOR = 1e-3  # abs_tol floor: forgive near-zero fp-reorder noise (sparse-MLA); calc_diff (5e-6) still gates aggregate


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    """Aggregate difference, verbatim from deep_gemm.testing.numeric.calc_diff
    (FlashMLA's get_cos_diff is the same function).

    Algebraically ||x-y||^2 / (||x||^2 + ||y||^2), so unlike plain cosine it is
    scale-SENSITIVE: y = k*x gives 1 - 2k/(1+k^2), i.e. 0.2 at k=0.5 or k=2.
    That is why no separate magnitude check is needed alongside it.
    """
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    return (1 - 2 * (x * y).sum() / denominator).item()


def spec(op: str, phase: str) -> dict:
    """The complete contract for one (op, phase). Nothing else may declare these."""
    fam = family(op)
    kind = {"gemm": "dense", "bmm": "dense", "moe": "masked_grouped",
            "mla": "mla_sparse", "fusion": "fusion_tuple"}.get(fam) or (
        "logits_ksrange" if phase == "prefill" else "logits_paged")
    d = dict(op=op, phase=phase, label=_LABEL[op], family=fam,
             backend=BACKEND[fam], output_kind=kind,
             peak_dtype="bf16" if fam == "mla" else "fp8",
             diff_tol=DIFF_TOL, rel_tol=REL_TOL, abs_tol_factor=ABS_TOL_FACTOR,
             sweep=list(DEFAULT_SWEEP[phase]), S=DEFAULT_S, seed=DEFAULT_SEED,
             has_output_buffer=fam in ("gemm", "moe", "fusion"))
    if fam == "fusion":
        cfg = FUSION_OPS[op]
        d.update(cfg)
        d.update(backend=cfg["backend"], output_kind=cfg["output_kind"],
                 has_output_buffer=cfg["has_output_buffer"],
                 output_arity=len(cfg["required_outputs"]),
                 peak_dtype="bf16" if cfg["kind"] in (
                     "indexer_k_norm_rope_store", "moe_swiglu_quant",
                     "router_gemm_topk", "router_topk_pad_mask",
                     "router_topk_deepep_ids",
                     "moe_shared_add_norm_quant",
                     "post_attn_norm_router") else "fp8")
        d.update(
            sweep=list(cfg.get("sweep", d["sweep"])),
            S=int(cfg.get("S", d["S"])),
        )
        if cfg["kind"] in ("norm_quant_gemm", "q_a_norm_quant_gemm"):
            d.update(rms_eps=RMS_EPS, quant_group=QUANT_GROUP)
        elif cfg["kind"] == "post_attn_norm_router":
            d.update(rms_eps=RMS_EPS)
        elif cfg["kind"] in ("o_proj_quant_gemm", "v_apply_quant_o_proj"):
            d.update(quant_group=cfg["group"])
    elif fam == "gemm":
        d.update(K=GEMM_OPS[op]["K"], N=GEMM_OPS[op]["N"], rows=GEMM_OPS[op]["rows"])
    elif fam == "bmm":
        d.update(K=BMM_OPS[op]["K"], N=BMM_OPS[op]["N"], batch=NUM_HEADS)
    elif fam == "moe":
        d.update(K=MOE_OPS[op]["K"], N=MOE_OPS[op]["N"], E=N_EXPERT,
                 experts_per_tok=EXPERTS_PER_TOK)
    return d


# ══════════════════════════════════════════════════════════════════════════
# Quantization helpers
# ══════════════════════════════════════════════════════════════════════════
def cast_to_fp8_per_tensor(x: torch.Tensor):
    """Per-tensor quant for bmm_fp8's cuBLAS path. PR1's cast_to_fp8_per_tensor
    and PR2's quant_per_tensor are the same math; this is it."""
    amax = x.abs().float().amax()
    scale = (amax / FP8_MAX).float().clamp(min=1e-12)
    return (x.float() / scale).to(torch.float8_e4m3fn), scale.view(1).to(x.device)


# ══════════════════════════════════════════════════════════════════════════
# Frozen inputs — ONE dict feeds both the reference and the candidate
# ══════════════════════════════════════════════════════════════════════════
def build_inputs(op: str, phase: str, M: int, S: int = DEFAULT_S,
                 device=None, seed: int = DEFAULT_SEED) -> dict:
    device = torch.device(device or "cuda:0")
    torch.manual_seed(seed)
    random.seed(seed)
    fam = family(op)
    if fam == "gemm":  return _build_gemm(op, phase, M, S, device)
    if fam == "bmm":   return _build_bmm(op, M, device)
    if fam == "moe":   return _build_moe(op, M, device)
    if fam == "mla":   return _build_mla(M, S, device)
    if fam == "fusion": return _build_fusion(op, phase, M, S, device)
    return _build_score(phase, M, S, device)


def _build_fusion(op, phase, M, S, device):
    """Build one of the production fusion-region contracts."""
    cfg = FUSION_OPS[op]
    kind = cfg["kind"]
    if kind == "norm_quant_gemm":
        return _build_norm_quant_gemm(cfg, M, device)
    if kind == "q_a_norm_quant_gemm":
        return _build_q_a_norm_quant_gemm(cfg, M, device)
    if kind == "o_proj_quant_gemm":
        return _build_o_proj_quant_gemm(cfg, M, device)
    if kind == "v_apply_quant_o_proj":
        return _build_v_apply_quant_o_proj(cfg, M, device)
    if kind == "indexer_q_rope_quant":
        return _build_indexer_q_rope_quant(cfg, phase, M, S, device)
    if kind == "indexer_k_norm_rope_store":
        return _build_indexer_k_norm_rope_store(cfg, phase, M, S, device)
    if kind == "moe_swiglu_quant":
        return _build_moe_swiglu_quant(cfg, M, device)
    if kind == "post_attn_norm_router":
        return _build_post_attn_norm_router(cfg, M, device)
    if kind == "router_gemm_topk":
        return _build_router_gemm_topk(cfg, M, device)
    if kind in ("router_topk_pad_mask", "router_topk_deepep_ids"):
        return _build_router_topk_pad_mask(cfg, M, device)
    if kind == "moe_shared_add_norm_quant":
        return _build_moe_shared_add_norm_quant(cfg, M, device)
    raise KeyError(f"unknown fusion kind {kind!r} for {op!r}")


def _fusion_common(cfg):
    return dict(fusion_kind=cfg["kind"], required_outputs=cfg["required_outputs"])


def _build_moe_shared_add_norm_quant(cfg, M, device):
    """Exact mutable inputs for the post-combine inter-layer boundary."""
    K = cfg["hidden"]
    shared = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    routed = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    residual = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn(K, dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        shared=shared,
        routed=routed,
        routed_scale=cfg["routed_scale"],
        residual=residual,
        norm_weight=norm_weight,
        eps=RMS_EPS,
        group_size=cfg["group"],
        rows=M,
        K=K,
        device=device,
        _shared0=shared.clone(),
        _routed0=routed.clone(),
        _residual0=residual.clone(),
    )


def _build_norm_quant_gemm(cfg, M, device):
    """Exact mutable inputs for the norm+quant+GEMM production region."""
    K, N = cfg["K"], cfg["N"]
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    residual = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn(K, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    w_fp8, w_scale = _dg_per_block_cast(w_bf16, use_ue8m0=True)

    # Production performs this transform once while loading weights. Passing the
    # raw f32 block scale makes fp8_gemm_nt repack it on every invocation and
    # creates an artificial denominator (measured as four extra graph nodes).
    w_scale = transform_scale_ue8m0(w_scale, mn=N)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        hidden=hidden,
        residual=residual,
        norm_weight=norm_weight,
        w_fp8=w_fp8,
        w_scale=w_scale,
        eps=RMS_EPS,
        group_size=QUANT_GROUP,
        rows=M,
        K=K,
        N=N,
        requires_bf16_output=cfg["requires_bf16_output"],
        device=device,
        out=out,
        # reference() mutates both tensors. poison() restores these copies before
        # candidate correctness; timed iterations independently clone all inputs.
        _hidden0=hidden.clone(),
        _residual0=residual.clone(),
    )


def _build_q_a_norm_quant_gemm(cfg, M, device):
    """Exact strided Q-LoRA RMSNorm/quant/q_b production region."""
    K, N = cfg["K"], cfg["N"]
    qkv_a_projection = torch.randn(
        M, cfg["input_stride"], dtype=torch.bfloat16, device=device
    )
    norm_weight = torch.randn(K, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    w_fp8, w_scale = _dg_per_block_cast(w_bf16, use_ue8m0=True)
    w_scale = transform_scale_ue8m0(w_scale, mn=N)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        qkv_a_projection=qkv_a_projection,
        norm_weight=norm_weight,
        w_fp8=w_fp8,
        w_scale=w_scale,
        out=out,
        eps=RMS_EPS,
        group_size=cfg["group"],
        rows=M,
        K=K,
        N=N,
        input_stride=cfg["input_stride"],
        device=device,
    )


def _build_o_proj_quant_gemm(cfg, M, device):
    """Exact packed-quant/o_proj boundary fed by attention's BF16 V output."""
    K, N = cfg["K"], cfg["N"]
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    w_fp8, w_scale = _dg_per_block_cast(w_bf16, use_ue8m0=True)
    w_scale = transform_scale_ue8m0(w_scale, mn=N)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        hidden=hidden,
        w_fp8=w_fp8,
        w_scale=w_scale,
        out=out,
        group_size=cfg["group"],
        rows=M,
        K=K,
        N=N,
        context_len=cfg["S"],
        compiled_dims="nk",
        device=device,
    )


def _build_v_apply_quant_o_proj(cfg, M, device):
    """Exact V-apply inputs, including production's K-major weight view."""
    heads, bmm_k, v_dim = cfg["heads"], cfg["bmm_k"], cfg["v_dim"]
    K, N = cfg["K"], cfg["N"]

    # FlashMLA writes [M,H,K] contiguous. V-apply consumes its transposed view,
    # whose head stride is 512 and row stride is the full 64*512 activation.
    a_parent = torch.randn(M, heads, bmm_k, dtype=torch.bfloat16, device=device)
    A_bf16 = a_parent.transpose(0, 1)
    expected_a_stride = (bmm_k, heads * bmm_k, 1)
    if A_bf16.stride() != expected_a_stride:
        raise RuntimeError(
            f"unexpected V activation stride {A_bf16.stride()}, "
            f"expected {expected_a_stride}"
        )

    # Model loading stores [head,N,K] and presents V-apply with a transposed
    # logical [head,K,N] view.  Replacing this with a row-major synthetic weight
    # changes both the kernel selected by nvjet and the memory traffic.
    b_parent = torch.randn(
        heads, v_dim, bmm_k, dtype=torch.bfloat16, device=device
    )
    B_bf16 = b_parent.transpose(-2, -1)
    expected_b_stride = (bmm_k * v_dim, 1, bmm_k)
    if B_bf16.stride() != expected_b_stride:
        raise RuntimeError(
            f"unexpected V weight stride {B_bf16.stride()}, expected {expected_b_stride}"
        )

    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    w_fp8, w_scale = _dg_per_block_cast(w_bf16, use_ue8m0=True)
    w_scale = transform_scale_ue8m0(w_scale, mn=N)
    out = torch.empty(M, N, dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        A_bf16=A_bf16,
        B_bf16=B_bf16,
        w_fp8=w_fp8,
        w_scale=w_scale,
        out=out,
        group_size=cfg["group"],
        rows=M,
        heads=heads,
        bmm_k=bmm_k,
        v_dim=v_dim,
        K=K,
        N=N,
        context_len=cfg["S"],
        compiled_dims="nk",
        expose_quant_abi=cfg["expose_quant_abi"],
        device=device,
    )


def _positions_and_cos_sin(phase, M, S, rope_dim, device):
    """Production-like RoPE table whose positions begin after an S-token cache."""
    if phase == "prefill":
        positions = torch.arange(S, S + M, dtype=torch.int64, device=device)
    else:
        # Decode M is batch size: every request has the same representative cache
        # length, rather than pretending the M rows are one contiguous extension.
        positions = torch.full((M,), S, dtype=torch.int64, device=device)
    max_position = S + M + 1
    half = rope_dim // 2
    inv_freq = 1.0 / (
        1_000_000.0 ** (torch.arange(half, device=device, dtype=torch.float32) / half)
    )
    angles = torch.arange(max_position, device=device, dtype=torch.float32)[:, None]
    angles = angles * inv_freq[None, :]
    # DSV3.2's kernels consume [cos..., sin...] in one fp32 row.
    cos_sin_cache = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    return positions, cos_sin_cache


def _build_indexer_q_rope_quant(cfg, phase, M, S, device):
    positions, cos_sin_cache = _positions_and_cos_sin(
        phase, M, S, cfg["rope_dim"], device)
    q_input = torch.randn(
        M, cfg["heads"], cfg["head_dim"], dtype=torch.bfloat16, device=device)
    head_gate = torch.randn(M, cfg["heads"], dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        q_input=q_input,
        head_gate=head_gate,
        weight_scale=cfg["head_dim"] ** -0.5 * cfg["heads"] ** -0.5,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        context_len=S,
    )


def _build_indexer_k_norm_rope_store(cfg, phase, M, S, device):
    positions, cos_sin_cache = _positions_and_cos_sin(
        phase, M, S, cfg["rope_dim"], device)
    # Production passes kw[:, :128], a non-contiguous view of the fused
    # [index-k | head-gate] projection.  Store the parent tensor so timed input
    # cloning cannot silently turn that view contiguous.
    k_projection = torch.randn(
        M, INDEXER_K_PROJ_DIM, dtype=torch.bfloat16, device=device)
    page_size = cfg["page_size"]
    slots = S + M
    num_pages = (slots + page_size - 1) // page_size
    cache = torch.randint(
        0, 256, (num_pages, HEAD_DIM_WITH_SF * page_size),
        dtype=torch.uint8, device=device)
    out_cache_loc = torch.arange(S, S + M, dtype=torch.int64, device=device)
    return dict(
        **_fusion_common(cfg),
        k_projection=k_projection,
        norm_weight=torch.randn(cfg["head_dim"], dtype=torch.float32, device=device),
        norm_bias=torch.randn(cfg["head_dim"], dtype=torch.float32, device=device),
        eps=RMS_EPS,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        out_cache_loc=out_cache_loc,
        cache=cache,
        _cache0=cache.clone(),
        page_size=page_size,
        context_len=S,
    )


def _masked_counts(
    M,
    experts=N_EXPERT,
    topk=EXPERTS_PER_TOK,
    *,
    route_total_ratio=(1, 1),
    route_distribution="multinomial",
):
    numerator, denominator = route_total_ratio
    total_m = (M * topk * numerator + denominator - 1) // denominator
    counts = [0] * experts
    if route_distribution == "multinomial":
        for _ in range(total_m):
            counts[random.randint(0, experts - 1)] += 1
    elif route_distribution == "single_expert":
        counts[random.randint(0, experts - 1)] = total_m
    else:
        raise ValueError(f"unknown route distribution {route_distribution!r}")
    expected_m = _round128(max((total_m + experts - 1) // experts, max(counts)))
    return counts, expected_m


def _build_moe_swiglu_quant(cfg, M, device):
    counts, expected_m = _masked_counts(
        M,
        cfg["E"],
        cfg["topk"],
        route_total_ratio=cfg.get("route_total_ratio", (1, 1)),
        route_distribution=cfg.get("route_distribution", "multinomial"),
    )
    expert_slab = int(cfg.get("expert_slab", expected_m))
    if expert_slab < max(counts):
        raise ValueError(
            f"expert_slab={expert_slab} cannot hold max masked_m={max(counts)}"
        )
    D = cfg["intermediate"]
    G = D // cfg["group"]
    gate_up = torch.randn(
        cfg["E"], expert_slab, 2 * D, dtype=torch.bfloat16, device=device)
    down_input = torch.empty(
        cfg["E"], expert_slab, D, dtype=torch.float8_e4m3fn, device=device)
    # This is the exact pre-transpose packed-UE8M0 ABI in DeepGemmRunner's
    # masked activation path.  The observable returned scale is its transpose.
    down_scale_storage = torch.empty(
        cfg["E"], G // 4, expert_slab, dtype=torch.int32, device=device)
    return dict(
        **_fusion_common(cfg),
        gate_up=gate_up,
        down_input=down_input,
        down_scale_storage=down_scale_storage,
        masked_m=torch.tensor(counts, dtype=torch.int32, device=device),
        source_assignments=M * cfg["topk"],
        received_assignments=sum(counts),
        cta_pool=M * cfg["topk"],
        route_profile=cfg.get("route_profile", "source_balanced_proxy"),
        ep_size=cfg.get("ep_size", 1),
        expected_m=expected_m,
        expert_slab=expert_slab,
        num_real_tokens=M,
        group_size=cfg["group"],
        topk=cfg["topk"],
        E=cfg["E"],
        intermediate=D,
    )


def _build_router_gemm_topk(cfg, M, device):
    hidden = torch.randn(M, cfg["K"], dtype=torch.bfloat16, device=device)
    # GLM stores the gate parameter in BF16 but production caches one FP32 copy.
    weight_bf16 = torch.randn(
        cfg["experts"], cfg["K"], dtype=torch.bfloat16, device=device)
    return dict(
        **_fusion_common(cfg),
        hidden=hidden,
        router_weight_bf16=weight_bf16,
        router_weight_fp32=weight_bf16.float(),
        correction_bias=(0.05 * torch.randn(
            cfg["experts"], dtype=torch.float32, device=device)),
        topk=cfg["topk"],
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
    )


def _build_post_attn_norm_router(cfg, M, device):
    """Exact mutable state at the post-attention sparse-MoE entry."""
    hidden = torch.randn(M, cfg["K"], dtype=torch.bfloat16, device=device)
    residual = torch.randn(M, cfg["K"], dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn(cfg["K"], dtype=torch.bfloat16, device=device)
    weight_bf16 = torch.randn(
        cfg["experts"], cfg["K"], dtype=torch.bfloat16, device=device
    )
    return dict(
        **_fusion_common(cfg),
        hidden=hidden,
        residual=residual,
        norm_weight=norm_weight,
        router_weight_bf16=weight_bf16,
        correction_bias=(0.05 * torch.randn(
            cfg["experts"], dtype=torch.float32, device=device)),
        eps=RMS_EPS,
        rows=M,
        K=cfg["K"],
        experts=cfg["experts"],
        topk=cfg["topk"],
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        _hidden0=hidden.clone(),
        _residual0=residual.clone(),
    )


def _build_router_topk_pad_mask(cfg, M, device):
    # Exercise an actual padded row for buckets above one.  Kernel work is the
    # same when num_valid==M, while M-1 also gates the observable -1 semantics.
    num_valid = M if M == 1 else M - 1
    return dict(
        **_fusion_common(cfg),
        router_logits=torch.randn(
            M, cfg["experts"], dtype=torch.float32, device=device),
        correction_bias=(0.05 * torch.randn(
            cfg["experts"], dtype=torch.float32, device=device)),
        num_token_non_padded=torch.tensor(
            num_valid, dtype=torch.int32, device=device),
        captured_m=M,
        topk=cfg["topk"],
        renormalize=True,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
    )


def _build_gemm(op, phase, M, S, device):
    cfg = GEMM_OPS[op]
    K, N = cfg["K"], cfg["N"]
    rows = S if (cfg["rows"] == "S_or_M" and phase == "prefill") else M
    x_bf16 = torch.randn(rows, K, dtype=torch.bfloat16, device=device)
    x_fp8, x_scale = _dg_per_token_cast(x_bf16, use_ue8m0=True)
    x_scale = get_mn_major_tma_aligned_tensor(x_scale)
    w_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=device)
    w_fp8, w_scale = _dg_per_block_cast(w_bf16, use_ue8m0=True)
    # Pre-allocated so the timed call does not also measure an allocation. It is
    # poisoned between the reference and the candidate — see poison().
    out = torch.empty(rows, N, dtype=torch.bfloat16, device=device)
    return dict(x_fp8=x_fp8, x_scale=x_scale, w_fp8=w_fp8, w_scale=w_scale,
                rows=rows, N=N, device=device, out=out)


def _build_bmm(op, M, device):
    cfg = BMM_OPS[op]
    K, N = cfg["K"], cfg["N"]
    B = NUM_HEADS
    A_fp8, A_scale = cast_to_fp8_per_tensor(
        torch.randn(B, M, K, dtype=torch.bfloat16, device=device))
    B_fp8, B_scale = cast_to_fp8_per_tensor(
        torch.randn(B, K, N, dtype=torch.bfloat16, device=device))
    return dict(A_fp8=A_fp8.view(B, M, K), B_fp8=B_fp8.view(B, K, N),
                A_scale=A_scale, B_scale=B_scale)


def _build_moe(op, M, device):
    cfg = MOE_OPS[op]
    K, N = cfg["K"], cfg["N"]
    E = N_EXPERT
    total_m = M * EXPERTS_PER_TOK
    counts = [0] * E
    for _ in range(total_m):
        counts[random.randint(0, E - 1)] += 1
    # PR2's fix, adopted. deep_gemm's masked kernel walks ceil(masked_m[e]/BLOCK_M)
    # M-blocks for expert e and indexes into [E, expected_m, .]; sizing the slab to
    # ceil(total_m/E) alone overflows whenever the multinomial is skewed, which it
    # is at every prefill shape (max bin 1055 vs 1024 at M=1024, 2096 vs 2048,
    # 4198 vs 4096). The overflow reads into the NEXT expert's rows — finite
    # garbage, no crash, and compare's slice clamps silently — so it is invisible
    # without this guard. PR1 lacks it.
    expected_m = _round128(max((total_m + E - 1) // E, max(counts)))
    x_bf16 = torch.randn(E, expected_m, K, dtype=torch.bfloat16, device=device)
    x_fp8 = torch.empty_like(x_bf16, dtype=torch.float8_e4m3fn)
    x_scale = torch.empty(E, expected_m, K // 128, dtype=torch.float32, device=device)
    for e in range(E):
        x_fp8[e], x_scale[e] = _dg_per_token_cast(x_bf16[e], use_ue8m0=True)
    w_bf16 = torch.randn(E, N, K, dtype=torch.bfloat16, device=device)
    w_fp8 = torch.empty(E, N, K, dtype=torch.float8_e4m3fn, device=device)
    w_scale = torch.empty(E, _round128(N) // 128, K // 128, dtype=torch.float32, device=device)
    for e in range(E):
        w_fp8[e], w_scale[e] = _dg_per_block_cast(w_bf16[e], use_ue8m0=True)
    out = torch.empty(E, expected_m, N, dtype=torch.bfloat16, device=device)
    return dict(x_fp8=x_fp8, x_scale=x_scale, w_fp8=w_fp8, w_scale=w_scale,
                masked_m=torch.tensor(counts, dtype=torch.int32, device=device),
                expected_m=expected_m, E=E, N=N, device=device, out=out)


def _build_mla(M, S, device):
    q = torch.randn(M, NUM_HEADS, D_QK, dtype=torch.bfloat16, device=device)
    kv = torch.randn(S, 1, D_QK, dtype=torch.bfloat16, device=device)
    tk = min(TOPK, S)
    indices = torch.stack([torch.randperm(S, device=device)[:tk]
                           for _ in range(M)]).view(M, 1, tk).to(torch.int32)
    return dict(q=q, kv=kv, indices=indices, sm_scale=D_QK ** -0.5, d_v=D_V)


def _build_score(phase, M, S, device):
    softmax_scale = INDEX_HEAD_DIM ** -0.5
    if phase == "prefill":
        q_bf16 = torch.randn(M, INDEX_N_HEADS, INDEX_HEAD_DIM,
                             dtype=torch.bfloat16, device=device)
        q_view = q_bf16.view(M, INDEX_N_HEADS, INDEX_HEAD_DIM // 128, 128)
        q_scale = (q_view.abs().float().amax(dim=-1) / FP8_MAX).clamp(min=1e-12)
        q_fp8 = (q_view.float() / q_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(
            M, INDEX_N_HEADS, INDEX_HEAD_DIM)
        k_bf16 = torch.randn(S, INDEX_HEAD_DIM, dtype=torch.bfloat16, device=device)
        k_view = k_bf16.view(S, INDEX_HEAD_DIM // 128, 128)
        k_scale = (k_view.abs().float().amax(dim=-1) / FP8_MAX).clamp(min=1e-12)
        k_fp8 = (k_view.float() / k_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(
            S, INDEX_HEAD_DIM)
        # PR1's fold, adopted. fp8_mqa_logits takes NO separate q scale: real
        # sglang (dsa_indexer.py) folds the per-token q_scale and the index
        # softmax_scale into `weights` before the call. PR2 skips this, so its
        # logits are off by a per-token factor — it has no correctness gate, so
        # nothing caught it.
        weights = (torch.randn(M, INDEX_N_HEADS, dtype=torch.float32, device=device)
                   * q_scale.squeeze(-1) * softmax_scale)
        return dict(q_fp8=q_fp8, k_fp8=k_fp8, k_scale=k_scale.squeeze(-1),
                    weights=weights,
                    ks=torch.zeros(M, dtype=torch.int32, device=device),
                    ke=torch.full((M,), S, dtype=torch.int32, device=device))

    # decode: paged KV, one page table per request
    nbps = (S + BLOCK_SIZE_KV - 1) // BLOCK_SIZE_KV
    total_blocks = nbps * M
    q_bf16 = torch.randn(M, 1, INDEX_N_HEADS, INDEX_HEAD_DIM,
                         dtype=torch.bfloat16, device=device)
    q_view = q_bf16.view(M * INDEX_N_HEADS, INDEX_HEAD_DIM // 128, 128)
    q_scale = (q_view.abs().float().amax(dim=-1) / FP8_MAX).clamp(min=1e-12)
    q_fp8 = (q_view.float() / q_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(
        M, 1, INDEX_N_HEADS, INDEX_HEAD_DIM)
    # Build the paged cache from REAL fp8-quantized data with scale=1.0: random
    # uint8 would contain fp8-NaN bit patterns and every logit would come back NaN.
    data = torch.randn(total_blocks, BLOCK_SIZE_KV, 1, 128, dtype=torch.bfloat16,
                       device=device).to(torch.float8_e4m3fn).view(torch.uint8)
    sf = torch.ones(total_blocks, BLOCK_SIZE_KV, 1, dtype=torch.float32,
                    device=device).view(torch.uint8).reshape(total_blocks, BLOCK_SIZE_KV, 1, 4)
    kv_cache_fp8 = torch.cat([data, sf], dim=-1).contiguous()
    weights = (torch.randn(M, INDEX_N_HEADS, dtype=torch.float32, device=device)
               * q_scale.view(M, INDEX_N_HEADS) * softmax_scale)
    seqlens = torch.full((M, 1), S, dtype=torch.int32, device=device)
    block_tables = torch.arange(total_blocks, dtype=torch.int32,
                                device=device).view(M, nbps)
    sched = deep_gemm.get_paged_mqa_logits_metadata(
        seqlens, BLOCK_SIZE_KV, deep_gemm.get_num_sms())
    return dict(q_fp8=q_fp8, kv_cache_fp8=kv_cache_fp8, weights=weights,
                seqlens=seqlens, block_tables=block_tables, schedule_metadata=sched,
                max_seq_len=nbps * BLOCK_SIZE_KV)


# ══════════════════════════════════════════════════════════════════════════
# Reference == the baseline kernel == the correctness oracle
# ══════════════════════════════════════════════════════════════════════════
def reference(op: str, phase: str, inputs: dict):
    fam = family(op)
    if fam == "gemm":
        out = inputs["out"]
        deep_gemm.fp8_gemm_nt((inputs["x_fp8"], inputs["x_scale"]),
                              (inputs["w_fp8"], inputs["w_scale"]), out)
        return out
    if fam == "bmm":
        return bmm_fp8(inputs["A_fp8"], inputs["B_fp8"],
                       inputs["A_scale"], inputs["B_scale"], torch.bfloat16)
    if fam == "moe":
        out = inputs["out"]
        deep_gemm.fp8_m_grouped_gemm_nt_masked(
            (inputs["x_fp8"], inputs["x_scale"]), (inputs["w_fp8"], inputs["w_scale"]),
            out, inputs["masked_m"], inputs["expected_m"])
        return out
    if fam == "fusion":
        return _reference_fusion(op, inputs)
    if fam == "mla":
        return flash_mla_sparse_fwd(inputs["q"], inputs["kv"], inputs["indices"],
                                    inputs["sm_scale"], inputs["d_v"])
    if phase == "prefill":
        return deep_gemm.fp8_mqa_logits(
            inputs["q_fp8"], (inputs["k_fp8"], inputs["k_scale"]), inputs["weights"],
            inputs["ks"], inputs["ke"], clean_logits=False)
    return deep_gemm.fp8_paged_mqa_logits(
        inputs["q_fp8"], inputs["kv_cache_fp8"], inputs["weights"], inputs["seqlens"],
        inputs["block_tables"], inputs["schedule_metadata"], inputs["max_seq_len"],
        clean_logits=False)


def _reference_fusion(op: str, inputs: dict):
    kind = FUSION_OPS[op]["kind"]
    if kind == "norm_quant_gemm":
        return _reference_norm_quant_gemm(inputs)
    if kind == "q_a_norm_quant_gemm":
        return _reference_q_a_norm_quant_gemm(inputs)
    if kind == "o_proj_quant_gemm":
        return _reference_o_proj_quant_gemm(inputs)
    if kind == "v_apply_quant_o_proj":
        return _reference_v_apply_quant_o_proj(inputs)
    if kind == "indexer_q_rope_quant":
        from sglang.jit_kernel.dsv4 import fused_q_indexer_rope_first_quant

        return fused_q_indexer_rope_first_quant(
            inputs["q_input"], inputs["head_gate"], inputs["weight_scale"],
            inputs["cos_sin_cache"], inputs["positions"])
    if kind == "indexer_k_norm_rope_store":
        from sglang.jit_kernel.dsv32 import fused_k_indexer_norm_rope_store

        cache = inputs["cache"]
        fused_k_indexer_norm_rope_store(
            inputs["k_projection"][:, :INDEX_HEAD_DIM], cache,
            inputs["out_cache_loc"], inputs["norm_weight"], inputs["norm_bias"],
            inputs["eps"], inputs["cos_sin_cache"], inputs["positions"],
            inputs["page_size"])
        return cache
    if kind == "moe_swiglu_quant":
        from sglang.jit_kernel.dsv4 import silu_and_mul_masked_post_quant

        silu_and_mul_masked_post_quant(
            inputs["gate_up"], inputs["down_input"],
            inputs["down_scale_storage"], inputs["group_size"], inputs["masked_m"],
            scale_ue8m0=True, topk=inputs["topk"], transposed=True)
        return inputs["down_input"], inputs["down_scale_storage"].transpose(-1, -2)
    if kind == "post_attn_norm_router":
        from sgl_kernel import fused_add_rmsnorm
        from sglang.jit_kernel.moe_fused_gate import moe_fused_gate

        hidden, residual = inputs["hidden"], inputs["residual"]
        fused_add_rmsnorm(
            hidden, residual, inputs["norm_weight"], inputs["eps"]
        )
        # Exact DeepseekV2Gate.forward() dispatch on SM100/SM103.
        if hidden.shape[0] <= 4:
            from sglang.jit_kernel.dsv3_router_gemm import dsv3_router_gemm

            logits = dsv3_router_gemm(
                hidden, inputs["router_weight_bf16"], out_dtype=torch.float32
            )
        else:
            from sglang.jit_kernel.dsv4 import linear_bf16_fp32

            logits = linear_bf16_fp32(
                hidden, inputs["router_weight_bf16"]
            )
        topk_weights, topk_ids = moe_fused_gate(
            logits, inputs["correction_bias"], inputs["topk"],
            scoring_func="sigmoid", renormalize=inputs["renormalize"],
            routed_scaling_factor=inputs["routed_scaling_factor"],
            apply_routed_scaling_factor_on_output=False,
        )
        return hidden, residual, topk_weights, topk_ids
    if kind == "router_gemm_topk":
        from sglang.jit_kernel.dsv4 import linear_bf16_fp32
        from sglang.jit_kernel.moe_fused_gate import moe_fused_gate

        logits = linear_bf16_fp32(
            inputs["hidden"], inputs["router_weight_bf16"])
        return moe_fused_gate(
            logits, inputs["correction_bias"], inputs["topk"],
            scoring_func="sigmoid", renormalize=inputs["renormalize"],
            routed_scaling_factor=inputs["routed_scaling_factor"],
            apply_routed_scaling_factor_on_output=False)
    if kind == "router_topk_pad_mask":
        from sglang.jit_kernel.dsv4 import mask_topk_ids
        from sglang.jit_kernel.moe_fused_gate import moe_fused_gate

        topk_weights, topk_ids = moe_fused_gate(
            inputs["router_logits"], inputs["correction_bias"], inputs["topk"],
            scoring_func="sigmoid", renormalize=inputs["renormalize"],
            routed_scaling_factor=inputs["routed_scaling_factor"],
            apply_routed_scaling_factor_on_output=False)
        mask_topk_ids(topk_ids, inputs["num_token_non_padded"])
        return topk_weights, topk_ids
    if kind == "router_topk_deepep_ids":
        from sglang.jit_kernel.dsv4 import mask_topk_ids
        from sglang.jit_kernel.moe_fused_gate import moe_fused_gate

        topk_weights, topk_ids = moe_fused_gate(
            inputs["router_logits"], inputs["correction_bias"], inputs["topk"],
            scoring_func="sigmoid", renormalize=inputs["renormalize"],
            routed_scaling_factor=inputs["routed_scaling_factor"],
            apply_routed_scaling_factor_on_output=False)
        mask_topk_ids(topk_ids, inputs["num_token_non_padded"])
        return topk_weights, topk_ids.to(torch.int64)
    if kind == "moe_shared_add_norm_quant":
        from sgl_kernel import fused_add_rmsnorm
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        shared = inputs["shared"]
        residual = inputs["residual"]
        # The first BF16 store/reload is observable and must not be algebraically
        # reassociated with the residual add inside a candidate megakernel.
        shared.add_(inputs["routed"], alpha=inputs["routed_scale"])
        fused_add_rmsnorm(
            shared, residual, inputs["norm_weight"], inputs["eps"]
        )
        x_fp8, x_scale = sglang_per_token_group_quant_fp8(
            shared,
            inputs["group_size"],
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        return shared, residual, x_fp8, x_scale
    raise KeyError(f"unknown fusion kind {kind!r}")


def _reference_norm_quant_gemm(inputs: dict):
    """Run the three stock kernels in the same order and ABI as production."""
    from sgl_kernel import fused_add_rmsnorm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8)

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
        # GLM-5.2's QKV seam forwards this normalized BF16 activation to the DSA
        # indexer. Omitting it makes an activation-spill-eliminating candidate look
        # deployable even though production still has to materialize the tensor.
        return out, residual, hidden
    return out, residual


def _reference_q_a_norm_quant_gemm(inputs: dict):
    """Run the exact strided q_a RMSNorm, quant, and q_b projection sequence."""
    from sgl_kernel import rmsnorm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    q_lora = inputs["qkv_a_projection"][:, : inputs["K"]]
    if q_lora.stride() != (inputs["input_stride"], 1):
        raise ValueError(
            f"q_lora must preserve production stride "
            f"({inputs['input_stride']}, 1); got {q_lora.stride()}"
        )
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


def _reference_o_proj_quant_gemm(inputs: dict):
    """Run production packed quant followed by fixed-N/K o_proj DeepGEMM."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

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


def _reference_v_apply_quant_o_proj(inputs: dict):
    """Run the exact V-apply producer/consumer Python sequence.

    CUDA Graph capture observes two nodes before o_proj: nvjet BF16 BMM and
    packed group quantization. The BMM's out= view is already batch-major.
    """
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    hidden = torch.empty(
        (inputs["rows"], inputs["K"]),
        dtype=torch.bfloat16,
        device=inputs["device"],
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


def poison(inputs: dict) -> bool:
    """Destroy the reference's answer in the shared output buffer.

    gemm/moe pre-allocate `out` and reference() writes into it, so cloning the
    reference output is not enough: the correct answer is still sitting in
    inputs["out"], and a candidate whose whole body is `return inputs["out"]`
    scores cosine 1.000000 having computed nothing (verified on B200). Filling
    with NaN makes that candidate fail instead. Returns whether anything was
    poisoned (False for the families that allocate their own output).
    """
    # Fusion reference() mutates both inputs in place. Restore them before the
    # candidate so both implementations solve the same problem.
    if torch.is_tensor(inputs.get("_hidden0")):
        inputs["hidden"].copy_(inputs["_hidden0"])
        inputs["residual"].copy_(inputs["_residual0"])

    if torch.is_tensor(inputs.get("_shared0")):
        inputs["shared"].copy_(inputs["_shared0"])
        inputs["routed"].copy_(inputs["_routed0"])
        inputs["residual"].copy_(inputs["_residual0"])

    kind = inputs.get("fusion_kind")
    if kind == "indexer_k_norm_rope_store":
        cache = inputs["cache"]
        cache.copy_(inputs["_cache0"])
        values, scales = _index_cache_views(cache, inputs["page_size"])
        pages, offsets = _cache_pages_offsets(
            inputs["out_cache_loc"], inputs["page_size"])
        # 0xff decodes to non-finite FP8 / FP32 values.  A candidate that returns
        # the cache without writing its assigned rows therefore fails the anomaly
        # gate instead of inheriting the reference answer.
        values[pages, offsets] = 0xFF
        scales[pages, offsets] = 0xFF
        return True
    if kind == "moe_swiglu_quant":
        inputs["down_input"].fill_(float("nan"))
        inputs["down_scale_storage"].fill_(0x7F7F7F7F)
        return True
    out = inputs.get("out")
    if torch.is_tensor(out):
        out.fill_(float("nan"))
        return True
    return False


# ══════════════════════════════════════════════════════════════════════════
# Comparison — mask by output_kind, then the three upstream layers
# ══════════════════════════════════════════════════════════════════════════
def _main(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def prepare(out, kind: str, inputs: dict) -> torch.Tensor:
    """Reduce a raw output to the flat vector that is actually compared."""
    if kind == "fusion_tuple":
        names = tuple(inputs["required_outputs"])
        expected = len(names)
        if not isinstance(out, (tuple, list)) or len(out) != expected:
            signature = "(" + ", ".join(names) + ")"
            detail = (f" of length {len(out)}"
                      if isinstance(out, (tuple, list)) else "")
            raise ValueError(
                f"fusion run(inputs) must return exactly {signature}; got "
                f"{type(out).__name__}{detail}")
        if not all(torch.is_tensor(t) for t in out):
            raise ValueError("every fusion output must be a torch.Tensor")
        return torch.cat([t.reshape(-1).float() for t in out])
    if kind == "q_a_norm_quant_tuple":
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError(
                "q_a fusion must return exactly (out, normed_bf16)"
            )
        projected, normed = out
        if not torch.is_tensor(projected) or not torch.is_tensor(normed):
            raise ValueError("q_a fusion outputs must both be tensors")
        expected_out = (inputs["rows"], inputs["N"])
        expected_norm = (inputs["rows"], inputs["K"])
        if projected.dtype is not torch.bfloat16 or projected.shape != expected_out:
            raise ValueError(
                f"out must be BF16 {expected_out}; got "
                f"{projected.dtype} {tuple(projected.shape)}"
            )
        if normed.dtype is not torch.bfloat16 or normed.shape != expected_norm:
            raise ValueError(
                f"normed_bf16 must be BF16 {expected_norm}; got "
                f"{normed.dtype} {tuple(normed.shape)}"
            )
        if not normed.is_contiguous():
            raise ValueError(
                f"normed_bf16 must be contiguous for the DSA ABI; got {normed.stride()}"
            )
        return torch.cat((projected.reshape(-1).float(), normed.reshape(-1).float()))
    if kind == "norm_router_tuple":
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            raise ValueError(
                "post-attention norm/router candidate must return exactly "
                "(normed_bf16, residual, topk_weights, topk_ids)"
            )
        normed, residual, weights, ids = out
        if not all(torch.is_tensor(t) for t in out):
            raise ValueError("every post-attention norm/router output must be a tensor")
        expected_hidden = (inputs["rows"], inputs["K"])
        expected_route = (inputs["rows"], inputs["topk"])
        for name, tensor in (("normed_bf16", normed), ("residual", residual)):
            if tensor.dtype is not torch.bfloat16 or tensor.shape != expected_hidden:
                raise ValueError(
                    f"{name} must be BF16 {expected_hidden}; got "
                    f"{tensor.dtype} {tuple(tensor.shape)}"
                )
            if not tensor.is_contiguous():
                raise ValueError(
                    f"{name} must be contiguous for the production ABI; "
                    f"got stride={tensor.stride()}"
                )
        if weights.dtype is not torch.float32 or weights.shape != expected_route:
            raise ValueError(
                f"topk_weights must be FP32 {expected_route}; got "
                f"{weights.dtype} {tuple(weights.shape)}"
            )
        if ids.dtype is not torch.int32 or ids.shape != expected_route:
            raise ValueError(
                f"topk_ids must be int32 {expected_route}; got "
                f"{ids.dtype} {tuple(ids.shape)}"
            )
        return torch.cat(
            (normed.reshape(-1).float(), residual.reshape(-1).float(),
             weights.reshape(-1), ids.reshape(-1).float())
        )
    if kind == "quant_gemm_tuple":
        if not isinstance(out, (tuple, list)) or len(out) != 3:
            raise ValueError(
                "quant+GEMM candidate must return exactly "
                "(out, x_fp8, packed_ue8m0_scale)"
            )
        projected, values, scales = out
        if not all(torch.is_tensor(t) for t in out):
            raise ValueError("every quant+GEMM output must be a torch.Tensor")
        expected_out = (inputs["rows"], inputs["N"])
        expected_values = (inputs["rows"], inputs["K"])
        expected_scales = (
            inputs["rows"], inputs["K"] // inputs["group_size"] // 4
        )
        if projected.dtype is not torch.bfloat16 or projected.shape != expected_out:
            raise ValueError(
                f"out must be BF16 {expected_out}; got "
                f"{projected.dtype} {tuple(projected.shape)}"
            )
        if values.dtype is not torch.float8_e4m3fn:
            raise ValueError(f"x_fp8 must be float8_e4m3fn; got {values.dtype}")
        if values.shape != expected_values or not values.is_contiguous():
            raise ValueError(
                f"x_fp8 must be contiguous {expected_values}; got "
                f"shape={tuple(values.shape)} stride={values.stride()}"
            )
        if scales.dtype is not torch.int32 or scales.shape != expected_scales:
            raise ValueError(
                f"packed UE8M0 scale must be int32 {expected_scales}; got "
                f"{scales.dtype} {tuple(scales.shape)}"
            )
        return torch.cat(
            (
                projected.reshape(-1).float(),
                values.contiguous().view(torch.uint8).reshape(-1).float(),
                scales.contiguous().view(torch.uint8).reshape(-1).float(),
            )
        )
    if kind == "norm_quant_tuple":
        names = tuple(inputs["required_outputs"])
        if not isinstance(out, (tuple, list)) or len(out) != len(names):
            signature = "(" + ", ".join(names) + ")"
            raise ValueError(
                f"fusion run(inputs) must return exactly {signature}; got "
                f"{type(out).__name__}"
            )
        normed, residual, values, scales = out
        if not all(torch.is_tensor(t) for t in out):
            raise ValueError("every norm+quant output must be a torch.Tensor")
        expected_shape = inputs["shared"].shape
        if normed.dtype is not torch.bfloat16 or normed.shape != expected_shape:
            raise ValueError(
                f"normed_bf16 must be BF16 {tuple(expected_shape)}; got "
                f"{normed.dtype} {tuple(normed.shape)}"
            )
        if residual.dtype is not torch.bfloat16 or residual.shape != expected_shape:
            raise ValueError(
                f"residual must be BF16 {tuple(expected_shape)}; got "
                f"{residual.dtype} {tuple(residual.shape)}"
            )
        if values.dtype is not torch.float8_e4m3fn:
            raise ValueError(f"x_fp8 must be float8_e4m3fn; got {values.dtype}")
        if values.shape != expected_shape or not values.is_contiguous():
            raise ValueError(
                f"x_fp8 must be contiguous {tuple(expected_shape)}; got "
                f"shape={tuple(values.shape)} stride={values.stride()}"
            )
        if scales.dtype is not torch.int32:
            raise ValueError(f"packed UE8M0 scale must be int32; got {scales.dtype}")
        M, K = expected_shape
        expected_scale_shape = (M, K // QUANT_GROUP // 4)
        if scales.shape != expected_scale_shape:
            raise ValueError(
                "packed UE8M0 scale has the wrong logical shape; got "
                f"{tuple(scales.shape)}, expected {expected_scale_shape}"
            )
        # Do not cast packed int32 directly to float32: values above 2^24 lose
        # low bits and can hide a wrong exponent byte. Compare both production
        # quant ABIs byte-for-byte after validating their physical layout, while
        # retaining numerical checks for BF16.
        return torch.cat(
            [
                normed.reshape(-1).float(),
                residual.reshape(-1).float(),
                values.contiguous().view(torch.uint8).reshape(-1).float(),
                scales.contiguous().view(torch.uint8).reshape(-1).float(),
            ]
        )
    if kind == "index_cache":
        if not torch.is_tensor(out):
            raise ValueError("indexer K fusion must return the updated cache tensor")
        values, scales = _index_cache_views(out, inputs["page_size"])
        pages, offsets = _cache_pages_offsets(
            inputs["out_cache_loc"], inputs["page_size"])
        value_rows = values[pages, offsets].contiguous().view(torch.float8_e4m3fn)
        scale_rows = scales[pages, offsets].contiguous().view(torch.float32)
        return (value_rows.float() * scale_rows.reshape(-1, 1)).reshape(-1)
    if kind == "masked_quant":
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            raise ValueError(
                "MoE activation fusion must return (down_input_fp8, packed_ue8m0_scale)")
        values, scales = out
        if not torch.is_tensor(values) or not torch.is_tensor(scales):
            raise ValueError("both MoE activation outputs must be tensors")
        parts = []
        for e, n_t in enumerate(inputs["masked_m"].tolist()):
            n = int(n_t)
            if n <= 0:
                continue
            parts.append(values[e, :n].reshape(-1).float())
            # Packed UE8M0 is a production ABI, not merely an equivalent numeric
            # scale.  Compare its four exponent bytes explicitly.
            parts.append(scales[e, :n].contiguous().view(torch.uint8).reshape(-1).float())
        return torch.cat(parts) if parts else values.reshape(-1).float()
    out = _main(out)
    if kind in ("dense", "mla_sparse"):
        return out.reshape(-1)
    if kind == "masked_grouped":
        masked_m = inputs["masked_m"]
        parts = [out[e, : int(masked_m[e].item())].reshape(-1)
                 for e in range(out.shape[0]) if int(masked_m[e].item()) > 0]
        return torch.cat(parts) if parts else out.reshape(-1)
    if kind == "logits_ksrange":
        S = out.shape[-1]
        col = torch.arange(S, device=out.device).view(1, -1)
        mask = (col >= inputs["ks"].view(-1, 1)) & (col < inputs["ke"].view(-1, 1))
        return (out * mask).reshape(-1)
    if kind == "logits_paged":
        S = out.shape[-1]
        col = torch.arange(S, device=out.device).view(1, -1)
        return (out[..., :S] * (col < inputs["seqlens"].view(-1, 1))).reshape(-1)
    raise ValueError(f"unknown output_kind {kind!r}")


def _index_cache_views(cache: torch.Tensor, page_size: int):
    """Logical FP8 values/scales in the production 132-byte paged row ABI."""
    if cache.dtype != torch.uint8 or cache.ndim != 2:
        raise ValueError(
            f"index cache must be 2-D uint8; got {tuple(cache.shape)} {cache.dtype}")
    expected = HEAD_DIM_WITH_SF * page_size
    if cache.shape[1] != expected:
        raise ValueError(
            f"index cache row bytes {cache.shape[1]} != 132*page_size={expected}")
    value_bytes = INDEX_HEAD_DIM * page_size
    values = cache[:, :value_bytes].reshape(-1, page_size, INDEX_HEAD_DIM)
    scales = cache[:, value_bytes:].reshape(-1, page_size, F32_B)
    return values, scales


def _cache_pages_offsets(out_cache_loc: torch.Tensor, page_size: int):
    return torch.div(out_cache_loc, page_size, rounding_mode="floor"), out_cache_loc % page_size


def compare(ref_out, cand_out, op: str, phase: str, inputs: dict) -> dict:
    """Three-layer correctness check, structured after FlashMLA's
    kernelkit.check_is_allclose (which is a superset of DeepGEMM's calc_diff gate):

      1. inf / -inf / nan must occupy the SAME positions in both.
      2. every element must satisfy (abs_err < abs_tol) OR (rel_err < rel_tol).
         The OR is load-bearing: large elements pass on relative error, near-zero
         elements pass on absolute error. Neither alone works — a small absolute
         perturbation near zero drives relative error to ~92%, while at |ref|~500
         a single bf16 ulp is an absolute error of 2.
      3. the aggregate calc_diff must be <= diff_tol.

    Returns every metric plus a decided `pass` and, on failure, a `reason` that
    names which layer rejected it.
    """
    s = spec(op, phase)
    kind = s["output_kind"]
    if kind in ("norm_quant_tuple", "quant_gemm_tuple"):
        # _correctness() clones the reference outputs before comparison. PyTorch
        # may compact a degenerate M=1/2 transposed view while cloning, so ABI
        # layout must be checked on the live candidate rather than in prepare(),
        # which intentionally handles both the cloned reference and candidate.
        expected_arity = 4 if kind == "norm_quant_tuple" else 3
        if not isinstance(cand_out, (tuple, list)) or len(cand_out) != expected_arity:
            raise ValueError(
                f"{kind} candidate must return {expected_arity} tensors before ABI checking"
            )
        scales = cand_out[-1]
        M = inputs["rows"]
        expected_scale_stride = (1, (M + 3) // 4 * 4)
        if not torch.is_tensor(scales) or scales.stride() != expected_scale_stride:
            raise ValueError(
                "packed UE8M0 scale must preserve its column-major ABI; got "
                f"stride={getattr(scales, 'stride', lambda: None)()}, expected "
                f"stride={expected_scale_stride}"
            )
    r = prepare(ref_out, kind, inputs).reshape(-1).float()
    c = prepare(cand_out, kind, inputs).reshape(-1).float()
    exact_bf16_mismatches = 0
    exact_fp8_mismatches = 0
    exact_scale_byte_mismatches = 0
    exact_residual_mismatches = 0
    exact_topk_id_mismatches = 0
    if kind == "q_a_norm_quant_tuple":
        exact_bf16_mismatches = int((ref_out[1] != cand_out[1]).sum().item())
    elif kind == "quant_gemm_tuple":
        exact_fp8_mismatches = int(
            (
                ref_out[1].contiguous().view(torch.uint8)
                != cand_out[1].contiguous().view(torch.uint8)
            ).sum().item()
        )
        exact_scale_byte_mismatches = int(
            (
                ref_out[2].contiguous().view(torch.uint8)
                != cand_out[2].contiguous().view(torch.uint8)
            ).sum().item()
        )
    elif kind == "norm_router_tuple":
        exact_bf16_mismatches = int((ref_out[0] != cand_out[0]).sum().item())
        exact_residual_mismatches = int((ref_out[1] != cand_out[1]).sum().item())
        exact_topk_id_mismatches = int((ref_out[3] != cand_out[3]).sum().item())
    if r.shape != c.shape:
        raise ValueError(
            f"shape mismatch: reference {tuple(r.shape)} vs candidate {tuple(c.shape)}")

    out = {"diff_tol": s["diff_tol"], "rel_tol": s["rel_tol"],
           "elements": int(r.numel())}
    if kind == "q_a_norm_quant_tuple":
        out["normed_bf16_exact"] = exact_bf16_mismatches == 0
        out["normed_bf16_mismatches"] = exact_bf16_mismatches
    elif kind == "quant_gemm_tuple":
        out["x_fp8_exact"] = exact_fp8_mismatches == 0
        out["x_fp8_byte_mismatches"] = exact_fp8_mismatches
        out["scale_exact"] = exact_scale_byte_mismatches == 0
        out["scale_byte_mismatches"] = exact_scale_byte_mismatches
    elif kind == "norm_router_tuple":
        out["normed_bf16_exact"] = exact_bf16_mismatches == 0
        out["normed_bf16_mismatches"] = exact_bf16_mismatches
        out["residual_exact"] = exact_residual_mismatches == 0
        out["residual_mismatches"] = exact_residual_mismatches
        out["topk_ids_exact"] = exact_topk_id_mismatches == 0
        out["topk_id_mismatches"] = exact_topk_id_mismatches

    # ── 1. anomalies, positionally ──
    # The harness NaN-poisons the shared output buffer, so a candidate that never
    # wrote its output arrives here as all-NaN and is named as such here, rather
    # than silently poisoning every downstream metric.
    for label, rm, cm in (("nan", torch.isnan(r), torch.isnan(c)),
                          ("+inf", r == float("inf"), c == float("inf")),
                          ("-inf", r == float("-inf"), c == float("-inf"))):
        if not torch.equal(rm, cm):
            n_c, n_r = int(cm.sum()), int(rm.sum())
            out.update(pass_=False, anomaly_ok=False, calc_diff=None,
                       max_abs_err=None, max_rel_err=None, abs_tol=None,
                       elementwise_failed=None)
            out["reason"] = (
                f"{label} in {n_c} candidate elements vs {n_r} reference "
                f"({100.0 * n_c / max(int(r.numel()), 1):.1f}% of the output)"
                + (" — the candidate never wrote its output"
                   if label == "nan" and n_r == 0 and n_c == int(r.numel()) else ""))
            return _finish(out)
        # Zero matched anomalies in both so they cannot poison the metrics below.
        r = r.masked_fill(rm, 0.0)
        c = c.masked_fill(cm, 0.0)
    out["anomaly_ok"] = True

    # ── diagnostic only: cosine + best-fit scale ──
    # Cosine is NOT a gate here, and cannot be: it is scale-invariant, so
    # reference*k scores 1.000000 for every positive k (verified at k = 0.5, 2.0,
    # 1000.0), and a dropped 448.0 or a wrong ue8m0 exponent is exactly that shape of
    # bug. But paired with calc_diff it *names* the failure, which neither does alone:
    # direction right + magnitude wrong is a scale error, direction wrong is an
    # algorithm/indexing/layout error, and those want completely different fixes.
    # best_fit_scale is the least-squares k for cand ~= k*ref, so a scale error reports
    # the factor to look for rather than leaving it to be guessed.
    rd, cd_ = r.double(), c.double()
    rn = torch.linalg.vector_norm(rd)
    cn = torch.linalg.vector_norm(cd_)
    dot = (rd * cd_).sum()
    out["cosine"] = (dot / (rn * cn)).item() if rn > 0 and cn > 0 else float("nan")
    out["best_fit_scale"] = (dot / (rn * rn)).item() if rn > 0 else float("nan")

    # ── 2. elementwise: abs OR rel ──
    abs_tol = max(s["abs_tol_factor"] * r.abs().max().item(), NEAR_ZERO_FLOOR)
    raw_abs = (c - r).abs()
    raw_rel = raw_abs / (r.abs() + 1e-6)
    pass_mask = (raw_abs < abs_tol) | (raw_rel < s["rel_tol"])
    n_fail = int((~pass_mask).sum())
    out.update(abs_tol=abs_tol,
               max_abs_err=raw_abs.max().item(), max_rel_err=raw_rel.max().item(),
               elementwise_failed=n_fail)

    # ── 3. aggregate ──
    out["calc_diff"] = calc_diff(r, c)

    if exact_bf16_mismatches:
        output_name = ("normalized BF16 MoE side output"
                       if kind == "norm_router_tuple"
                       else "normalized BF16 DSA side output")
        out.update(pass_=False, reason=(
            f"{output_name} differs in "
            f"{exact_bf16_mismatches} elements; this ABI is byte-exact"))
        return _finish(out)

    if exact_residual_mismatches or exact_topk_id_mismatches:
        out.update(pass_=False, reason=(
            "post-attention production ABI is not exact: "
            f"residual mismatches={exact_residual_mismatches}, "
            f"top-k ID mismatches={exact_topk_id_mismatches}"
        ))
        return _finish(out)

    if exact_fp8_mismatches or exact_scale_byte_mismatches:
        out.update(pass_=False, reason=(
            "packed activation ABI is not byte-exact: "
            f"x_fp8 mismatches={exact_fp8_mismatches}, "
            f"scale-byte mismatches={exact_scale_byte_mismatches}"
        ))
        return _finish(out)

    if n_fail:
        bad = ~pass_mask
        out.update(pass_=False, reason=(
            f"{n_fail}/{int(r.numel())} elements fail both tolerances "
            f"(abs<{abs_tol:.3e} or rel<{s['rel_tol']:.3e}); worst offender "
            f"abs={raw_abs[bad].max().item():.3e} rel={raw_rel[bad].max().item():.3e}"
            + _diagnose(out)))
        return _finish(out)
    if abs(out["calc_diff"]) > s["diff_tol"]:
        out.update(pass_=False, reason=(
            f"calc_diff {out['calc_diff']:.3e} > {s['diff_tol']:.1e} — every element is "
            f"within tolerance but the output is systematically off" + _diagnose(out)))
        return _finish(out)
    out.update(pass_=True, reason=None)
    return _finish(out)


def _diagnose(out: dict) -> str:
    """Turn cosine + best_fit_scale into the sentence that says which bug this is."""
    cos, k = out.get("cosine"), out.get("best_fit_scale")
    if cos is None or math.isnan(cos):
        return ""
    if cos > 0.999:
        return (f". Direction is right (cosine {cos:.6f}) and the output is ~{k:.4g}x the "
                f"reference — a magnitude error, not an algorithm one. Look at the "
                f"dequant scale, the ue8m0 exponent, or a dropped 448.0")
    return (f". Direction is wrong (cosine {cos:.6f}), so this is not a scale error — "
            f"look at the algorithm, the indexing, or the layout")


def _finish(out: dict) -> dict:
    out["pass"] = out.pop("pass_")
    return out


# ══════════════════════════════════════════════════════════════════════════
# Cost model (PR2) — verified bit-exact against rewardbench, 12 ops x 5 shapes
# ══════════════════════════════════════════════════════════════════════════
def cost(op: str, phase: str, M: int, S: int = DEFAULT_S):
    """(flops, bytes_hbm, compute_dtype) for one shape."""
    fam = family(op)
    if fam == "gemm":
        cfg = GEMM_OPS[op]
        K, N = cfg["K"], cfg["N"]
        rows = S if (cfg["rows"] == "S_or_M" and phase == "prefill") else M
        byts = (rows * K * FP8_B + N * K * FP8_B + rows * N * BF16_B
                + rows * (K // 128) * F32_B                    # per-token x scale
                + math.ceil(N / 128) * (K // 128) * F32_B)     # per-block w scale
        return 2.0 * rows * K * N, float(byts), "fp8"
    if fam == "bmm":
        cfg = BMM_OPS[op]
        K, N, B = cfg["K"], cfg["N"], NUM_HEADS
        byts = B * M * K * FP8_B + B * K * N * FP8_B + B * M * N * BF16_B
        return 2.0 * B * M * K * N, float(byts), "fp8"
    if fam == "moe":
        cfg = MOE_OPS[op]
        K, N, E = cfg["K"], cfg["N"], N_EXPERT
        total_m = M * EXPERTS_PER_TOK
        byts = (total_m * K * FP8_B + E * N * K * FP8_B + total_m * N * BF16_B
                + total_m * (K // 128) * F32_B
                + E * math.ceil(N / 128) * (K // 128) * F32_B)
        return 2.0 * total_m * K * N, float(byts), "fp8"
    if fam == "fusion":
        cfg = FUSION_OPS[op]
        kind = cfg["kind"]
        if kind == "norm_quant_gemm":
            K, N = cfg["K"], cfg["N"]
            # Minimum traffic a fully fused implementation must perform. Quantized
            # activation/scales are internal and need not spill. The QKV seam has one
            # extra mandatory BF16 write because the DSA indexer consumes that tensor.
            byts = (M * K * BF16_B * 2          # read hidden + residual
                    + K * BF16_B                # norm weight
                    + N * K * FP8_B             # packed FP8 weight
                    + N * math.ceil(K / 128 / 4) * F32_B
                    + M * K * BF16_B            # write updated residual
                    + M * N * BF16_B)           # write projection output
            if cfg["requires_bf16_output"]:
                byts += M * K * BF16_B
            return 2.0 * M * K * N, float(byts), "fp8"
        if kind == "q_a_norm_quant_gemm":
            K, N = cfg["K"], cfg["N"]
            # A full producer/consumer megakernel need not spill FP8 values or
            # scales, but normalized BF16 remains mandatory for the DSA branch.
            byts = (M * K * BF16_B + K * BF16_B
                    + N * K * FP8_B
                    + N * math.ceil(K / 128 / 4) * F32_B
                    + M * K * BF16_B + M * N * BF16_B)
            return 2.0 * M * K * N, float(byts), "fp8"
        if kind == "o_proj_quant_gemm":
            K, N = cfg["K"], cfg["N"]
            activation_scale_bytes = M * (K // cfg["group"])
            weight_scale_bytes = N * math.ceil(K / 128 / 4) * F32_B
            # The exact producer task exposes the packed activation ABI as well
            # as the projection. Count its write and the consumer's read once.
            byts = (M * K * BF16_B
                    + 2 * M * K * FP8_B
                    + 2 * activation_scale_bytes
                    + N * K * FP8_B + weight_scale_bytes
                    + M * N * BF16_B)
            return 2.0 * M * K * N, float(byts), "fp8"
        if kind == "v_apply_quant_o_proj":
            H, BK, VN = cfg["heads"], cfg["bmm_k"], cfg["v_dim"]
            K, N = cfg["K"], cfg["N"]
            activation_scale_bytes = M * (K // cfg["group"])
            weight_scale_bytes = N * math.ceil(K / 128 / 4) * F32_B
            # Minimum traffic for the declared observable contract.  V-apply's
            # BF16 and layout-materialized intermediates are never mandatory.
            byts = (H * M * BK * BF16_B + H * BK * VN * BF16_B
                    + N * K * FP8_B + weight_scale_bytes
                    + M * N * BF16_B)
            if cfg["expose_quant_abi"]:
                # Exact producer bytes are written once and consumed once.
                byts += 2 * M * K * FP8_B + 2 * activation_scale_bytes
            flops = 2.0 * H * M * BK * VN + 2.0 * M * K * N
            return flops, float(byts), "fp8"
        if kind == "indexer_q_rope_quant":
            H, D, R = cfg["heads"], cfg["head_dim"], cfg["rope_dim"]
            byts = (M * H * D * BF16_B + M * H * BF16_B
                    + M * R * F32_B + M * F32_B
                    + M * H * D * FP8_B + M * H * F32_B)
            # Approximate elementwise work: RoPE, max-reduction/scale and quant.
            return float(M * H * (6 * R + 4 * D)), float(byts), "fp8"
        if kind == "indexer_k_norm_rope_store":
            D, R = cfg["head_dim"], cfg["rope_dim"]
            byts = (M * D * BF16_B + 2 * D * F32_B + M * R * F32_B
                    + M * 8 + M * HEAD_DIM_WITH_SF)
            # LayerNorm plus RoPE and per-row absmax/quantization.
            return float(M * (10 * D + 6 * R)), float(byts), "bf16"
        if kind == "moe_swiglu_quant":
            # Cost the destination-rank work declared by the task.  M*topk is
            # only one source rank's assignments (and the EP mean); route skew
            # can make sum(masked_m) larger without changing the CTA pool.
            numerator, denominator = cfg.get("route_total_ratio", (1, 1))
            total_m = (
                M * cfg["topk"] * numerator + denominator - 1
            ) // denominator
            D = cfg["intermediate"]
            scale_bytes = total_m * (D // cfg["group"])
            byts = total_m * 2 * D * BF16_B + total_m * D * FP8_B + scale_bytes
            return float(total_m * D * 8), float(byts), "bf16"
        if kind == "post_attn_norm_router":
            K, E, topk = cfg["K"], cfg["experts"], cfg["topk"]
            # Minimum traffic for a true combined region. The normalized BF16
            # activation and updated residual remain observable; only the MxE
            # FP32 logits and kernel boundaries may disappear.
            byts = (2 * M * K * BF16_B + K * BF16_B
                    + E * K * BF16_B + E * F32_B
                    + 2 * M * K * BF16_B
                    + M * topk * (F32_B + F32_B))
            flops = 2.0 * M * K * E + float(M * K * 12 + M * E * 16)
            return flops, float(byts), "bf16"
        if kind == "router_gemm_topk":
            K, E = cfg["K"], cfg["experts"]
            # A fully fused consumer need not materialize/read the MxE logits.
            byts = (M * K * BF16_B + E * K * BF16_B + E * F32_B
                    + M * cfg["topk"] * (F32_B + F32_B))
            return 2.0 * M * K * E, float(byts), "bf16"
        if kind == "router_topk_pad_mask":
            E, topk = cfg["experts"], cfg["topk"]
            # Approximate sigmoid/ranking work. The gate is paired latency; this
            # byte model mainly documents that a fused implementation removes
            # the second read/write of the M*topk ID tensor.
            byts = M * E * F32_B + E * F32_B + M * topk * (F32_B + F32_B)
            return float(M * E * 16), float(byts), "bf16"
        if kind == "router_topk_deepep_ids":
            E, topk = cfg["experts"], cfg["topk"]
            # Reference additionally reads int32 IDs and writes int64 IDs.
            byts = (M * E * F32_B + E * F32_B
                    + M * topk * (F32_B + F32_B + 8))
            return float(M * E * 16), float(byts), "bf16"
        if kind == "moe_shared_add_norm_quant":
            K = cfg["hidden"]
            # Minimum one-kernel traffic: three BF16 inputs plus norm weight;
            # updated residual, normalized BF16, FP8 values and packed one-byte
            # UE8M0 scale per 128 values are all observable outputs.
            byts = (3 * M * K * BF16_B + K * BF16_B
                    + 2 * M * K * BF16_B + M * K * FP8_B
                    + M * (K // cfg["group"]))
            return float(M * K * 12), float(byts), "bf16"
        raise KeyError(f"unknown fusion kind {kind!r}")
    if fam == "mla":
        tk = min(TOPK, S)
        # KV dedup: gathered rows saturate at the latent cache, so KV traffic stops
        # growing with batch once tk*M >= S. PR1 and PR2 agree on the dedup here.
        kv_rows = min(tk * M, S)
        byts = (M * NUM_HEADS * D_QK * BF16_B + kv_rows * D_QK * BF16_B
                + M * NUM_HEADS * D_V * BF16_B + M * tk * F32_B)   # int32 indices
        return 2.0 * NUM_HEADS * M * tk * (D_QK + D_V), float(byts), "bf16"
    # score
    h, hd = INDEX_N_HEADS, INDEX_HEAD_DIM
    q_b, w_b, logits_b = M * h * hd * FP8_B, M * h * F32_B, M * S * F32_B
    if phase == "prefill":
        byts = q_b + S * hd * FP8_B + S * F32_B + w_b + logits_b
    else:
        nbps = (S + BLOCK_SIZE_KV - 1) // BLOCK_SIZE_KV
        byts = q_b + (nbps * M) * BLOCK_SIZE_KV * HEAD_DIM_WITH_SF + w_b + logits_b
    return 2.0 * M * S * h * hd, float(byts), "fp8"


def reward(latency_ms: float, flops: float, bytes_hbm: float, compute_dtype: str,
           attainable_bw: float | None = None, peaks: dict | None = None) -> dict:
    """Bound-aware roofline utilisation (PR2). Collapses exactly to compute_util
    when compute-bound and bw_util when memory-bound. NOT clamped: a value > 1
    means the byte model undercounts real traffic, and callers should surface it
    rather than hide it.

    `attainable_bw` (bytes/s), when given, is a measured pure-copy ceiling for this
    byte footprint (see bin/bw_ceiling.py). It adds achievability-honest fields
    ALONGSIDE the spec-peak reward — small transfers cannot reach spec HBM, so a
    memory-bound op near its attainable ceiling is at its real roof — and never
    changes the existing reward number."""
    peaks = peaks or PEAKS
    peak = float(peaks[f"peak_flops_{compute_dtype}"])
    hbm_bytes_per_s = float(peaks["hbm_bytes_per_s"])
    lat_s = latency_ms * 1e-3
    ai = flops / bytes_hbm
    ridge = peak / hbm_bytes_per_s
    achieved_flops, achieved_bw = flops / lat_s, bytes_hbm / lat_s
    ceiling = min(peak, ai * hbm_bytes_per_s)
    out = {
        "latency_ms": latency_ms, "tflops": achieved_flops / 1e12,
        "gbps": achieved_bw / 1e9, "arithmetic_intensity": ai, "ridge": ridge,
        "bound": "compute" if ai >= ridge else "memory",
        "compute_util": achieved_flops / peak, "bw_util": achieved_bw / hbm_bytes_per_s,
        "reward": achieved_flops / ceiling if ceiling > 0 else 0.0,
        "compute_dtype": compute_dtype,
    }
    if attainable_bw and attainable_bw > 0:
        out["attainable_bw_gbps"] = attainable_bw / 1e9
        out["attainable_frac_of_peak"] = attainable_bw / hbm_bytes_per_s
        # honest memory-bound utilisation: achieved vs what a pure copy of this
        # footprint actually sustains, not vs the physically-unreachable spec peak.
        out["bw_util_attainable"] = achieved_bw / attainable_bw
    return out


# ══════════════════════════════════════════════════════════════════════════
# The agent-facing problem statement — generated, so it cannot drift
# ══════════════════════════════════════════════════════════════════════════
PROBLEM_SCHEMA_VERSION = "1.0"

BASELINE_CAVEAT = (
    "This is deep_gemm's f32-blockwise-scale path, NOT SGLang's production dispatch "
    "(deepgemm_w8a8_block_fp8_linear_with_fallback, which passes int32-packed ue8m0 "
    "scales to w8a8_block_fp8_matmul_deepgemm). Both land in deep_gemm; only the scale "
    "representation differs. Measured on B200 under this exact timing protocol, o_proj "
    "decode: production 33.1us vs this reference 53.3us at M=16 — production is ~1.6x "
    "FASTER. So reproducing SGLang's production call scores a ~1.6x 'win' here having "
    "improved nothing: a sub-1.6x speedup does not mean beating production. Kept "
    "deliberately — opbench (PR1) and rewardbench (PR2) agree on this definition and it "
    "is the frozen, verified standard."
)

FUSION_BASELINE_CAVEAT = (
    "Fusion-region baselines use the exact SGLang production call sequence and "
    "observable ABI for that site, including packed int32 UE8M0 scales and paged "
    "cache layout where applicable. They do not inherit the leaf-GEMM baseline's "
    "~1.6x null line. A candidate must beat the whole named region, not a decomposed "
    "or unpacked surrogate."
)

ACCEPTED_CANDIDATE_FORMS = [
    "Python / PyTorch — a .py defining run(inputs)",
    "Triton — @triton.jit / @triton.autotune live in that same .py; nothing special needed",
    "CUDA .cu — pass a directory holding candidate.py + the .cu, and let candidate.py "
    "torch.utils.cpp_extension.load() it at import time (compilation happens outside the "
    "timed window). A bare .cu cannot be passed: nothing in it says which __global__ to "
    "launch, with what grid, or how the inputs dict maps to its arguments. run(inputs) is "
    "that missing statement, and it is the whole ABI.",
]


def problem(op: str, phase: str, device=None) -> dict:
    """The complete problem definition as data. `describe()` renders exactly this, so
    the prose and the JSON cannot disagree.

    Tensor shapes and dtypes are read off a REAL build_inputs() call rather than
    transcribed, so neither can disagree with what the harness actually runs. Pass
    `device` to include them; without a GPU that section is omitted, not guessed.
    """
    s = spec(op, phase)
    fam = s["family"]

    math_notes = []
    if fam == "gemm":
        rows = "S" if s["rows"] == "S_or_M" and phase == "prefill" else "M"
        expr = f"out[{rows},{s['N']}] = x_fp8[{rows},{s['K']}] @ w_fp8[{s['N']},{s['K']}].T"
        dims = {"K": s["K"], "N": s["N"], "rows": rows}
        if rows == "S":
            math_notes.append(
                f"rows = S = {s['S']} (every KV token), not M — all prefill shapes are "
                f"the same single GEMM. Intended; PR1 and PR2 agree.")
    elif fam == "bmm":
        expr = (f"out[{s['batch']},M,{s['N']}] = A[{s['batch']},M,{s['K']}] @ "
                f"B[{s['batch']},{s['K']},{s['N']}]")
        dims = {"K": s["K"], "N": s["N"], "batch": s["batch"]}
        math_notes.append("per-tensor fp8 scales (cuBLAS path), not blockwise")
    elif fam == "moe":
        expr = (f"masked grouped GEMM over E={s['E']} experts, K={s['K']} N={s['N']}, "
                f"top_k={s['experts_per_tok']}")
        dims = {"K": s["K"], "N": s["N"], "E": s["E"], "top_k": s["experts_per_tok"]}
        math_notes.append(
            f"rows are replicated M*{s['experts_per_tok']} and bucketed into experts by a "
            f"seeded multinomial (masked_m); expected_m is the per-expert slab capacity "
            f"and is sized to hold the largest bin.")
    elif fam == "fusion":
        fkind = s["kind"]
        required = "(" + ", ".join(s["required_outputs"]) + ")"
        dims = {"production_site": s["production_site"]}
        math_notes += [
            "THIS TASK IS A PRODUCTION REGION, NOT AN ISOLATED LEAF. Its reference is "
            "the exact SGLang call sequence/ABI at the named site.",
            f"run(inputs) MUST return exactly {required}; every logical output is gated.",
        ]
        if fkind == "norm_quant_gemm":
            expr = (f"residual += hidden ; h = RMSNorm(residual)*norm_weight ; "
                    f"(x_fp8,x_scale) = per_token_group_quant_fp8(h, "
                    f"{s['quant_group']}, ue8m0) ; out[M,{s['N']}] = "
                    f"x_fp8[M,{s['K']}] @ w_fp8[{s['N']},{s['K']}].T")
            dims.update(K=s["K"], N=s["N"], group=s["quant_group"], eps=s["rms_eps"])
            math_notes += [
                ("QKV REQUIREMENT: normed_bf16 is consumed by the DSA indexer; older "
                 "two-output experiments omitted this mandatory write."
                 if s["requires_bf16_output"] else
                 "This post-attention expert-gate seam has no BF16 side consumer."),
                "reference() mutates hidden and residual; the harness restores both "
                "before candidate correctness and clones them outside timing.",
            ]
        elif fkind == "q_a_norm_quant_gemm":
            expr = (f"q = qkv_a_projection[M,{s['input_stride']}][:,:{s['K']}] ; "
                    f"normed_bf16 = RMSNorm(q)*norm_weight ; "
                    f"(x_fp8,x_scale) = packed-UE8M0 group quant(normed_bf16) ; "
                    f"out[M,{s['N']}] = x_fp8[M,{s['K']}] @ "
                    f"w_fp8[{s['N']},{s['K']}].T")
            dims.update(K=s["K"], N=s["N"], group=s["quant_group"],
                        eps=s["rms_eps"], input_row_stride=s["input_stride"],
                        context_len=s["S"])
            math_notes += [
                "The q_lora input is a non-contiguous view with row stride 2624; "
                "cloning it into a contiguous [M,2048] tensor changes the ABI.",
                "Production nsys contains 78 exact q_a RMSNorm -> quant -> q_b "
                "DeepGEMM contexts per replay. The final paired stock trace has "
                "4.256 us p50 for norm+quant and 14.368 us including q_b.",
                "normed_bf16 is consumed concurrently by the DSA indexer and must "
                "match byte-for-byte; q_b consumes the packed FP8 representation.",
                "A GEMM prologue that repeats RMSNorm or quantization per N tile is "
                "outside the contract; each activation row must be normalized once.",
            ]
        elif fkind == "o_proj_quant_gemm":
            expr = (f"(x_fp8,x_scale) = packed-UE8M0 group-{s['group']} quant("
                    f"attention_v_bf16[M,{s['K']}]) ; out[M,{s['N']}] = "
                    f"x_fp8[M,{s['K']}] @ w_fp8[{s['N']},{s['K']}].T")
            dims.update(K=s["K"], N=s["N"], group=s["group"],
                        context_len=s["S"], compiled_dims="nk")
            math_notes += [
                "The input shape is the flattened [M,64,256] BF16 V-apply output "
                "from the real B300 trace; no synthetic K padding is permitted.",
                "The reference uses production column-major/TMA-aligned packed UE8M0 "
                "scales and the fixed-N/K o_proj DeepGEMM registry entry.",
                "FP8 codes and packed scale bytes are gated exactly in addition to "
                "the BF16 projection, so a faster producer remains drop-in compatible.",
                "The S=32768 axis records the fixed KV-cache deployment condition. "
                "This local region does not read KV itself; end-to-end acceptance still "
                "requires the 8-GPU 32K-cache decode lane.",
            ]
        elif fkind == "v_apply_quant_o_proj":
            expr = (
                f"v_bf16[64,M,{s['v_dim']}] = A_bf16[64,M,{s['bmm_k']}] @ "
                f"B_bf16[64,{s['bmm_k']},{s['v_dim']}] into a batch-major "
                f"[M,{s['K']}] out= view ; "
                f"packed group-{s['group']} quant ; out[M,{s['N']}] = "
                f"x_fp8[M,{s['K']}] @ w_fp8[{s['N']},{s['K']}].T"
            )
            dims.update(
                heads=s["heads"],
                bmm_k=s["bmm_k"],
                v_dim=s["v_dim"],
                K=s["K"],
                N=s["N"],
                group=s["group"],
                context_len=s["S"],
                compiled_dims="nk",
            )
            math_notes += [
                "A_bf16 is the production transposed attention view with stride "
                "(512,32768,1); B_bf16 is K-major with stride (131072,1,512).",
                "Production torch.bmm writes through an out= transposed view directly "
                "into batch-major [M,16384] storage. There is no layout-copy kernel; "
                "a baseline that inserts one materially overstates fusion speedup.",
                (
                    "FP8 codes and packed scale bytes are observable and byte-exact; "
                    "this is the drop-in producer gate."
                    if s["expose_quant_abi"]
                    else "Only the BF16 o_proj result is observable, so a true "
                    "BMM-to-GEMM megakernel may keep quantized intermediates on chip."
                ),
                "S=32768 records the real fixed-KV deployment lane. This compute "
                "region does not read KV directly; final acceptance remains paired "
                "8-GPU decode nsys and end-to-end measurement.",
            ]
        elif fkind == "indexer_q_rope_quant":
            expr = ("RoPE(q_bf16) -> per-(token,head) FP8 quant; emit q_fp8 and "
                    "head_gate * index_softmax_scale * q_scale")
            dims.update(heads=s["heads"], head_dim=s["head_dim"], rope_dim=s["rope_dim"])
            math_notes += [
                "RoPE positions begin at S=65536: decode rows represent independent "
                "requests at that cache length; prefill rows are the incremental span S:S+M.",
                "B300 already executes this as one fused kernel. The task is to beat that "
                "production fusion, not to claim the decomposition saving as a win.",
            ]
        elif fkind == "indexer_k_norm_rope_store":
            expr = ("LayerNorm(k_bf16) -> leading-64 RoPE -> per-row FP8 quant -> "
                    "write [128 fp8 bytes + f32 scale] into paged index-K cache")
            dims.update(head_dim=s["head_dim"], rope_dim=s["rope_dim"],
                        page_size=s["page_size"], context_len=s["S"])
            math_notes += [
                "The input is the non-contiguous [:, :128] view of the fused 160-wide "
                "index-K/head-gate projection, matching production stride.",
                "The task allocates a real S+M paged cache and writes slots after the "
                "existing S=65536 context. Correctness dequantizes only those assigned rows.",
                "B300 already executes norm+RoPE+quant+store in one kernel; this task makes "
                "that fused cache ABI available for further B200 tuning.",
            ]
        elif fkind == "moe_swiglu_quant":
            expr = ("masked W13 bf16 output -> SiLU(gate)*up -> per-128 FP8 quant -> "
                    "packed UE8M0 scale for masked W2")
            dims.update(E=s["E"], intermediate=s["intermediate"], group=s["group"],
                        topk=s["topk"])
            if "expert_slab" in s:
                numerator, denominator = s.get("route_total_ratio", (1, 1))
                dims.update(
                    physical_expert_slab=s["expert_slab"],
                    source_assignments="M*topk",
                    received_assignments=(
                        f"ceil(M*topk*{numerator}/{denominator})"
                    ),
                    cta_pool="M*topk",
                    route_profile=s.get("route_profile"),
                    stock_grid_x=s["expert_slab"] * s["topk"],
                )
            math_notes += [
                "Only masked_m[e] rows per expert are observable; padded slab rows are poison.",
                "Packed UE8M0 bytes are part of the downstream DeepGEMM ABI and are gated, "
                "not treated as an interchangeable float-scale representation.",
            ]
            if "expert_slab" in s:
                math_notes += [
                    "B300 production keeps the physical expert slab T=8192 even at "
                    "decode M=16. The task must not shrink it to expected_m=128.",
                    "M*topk is source-rank work and the mean EP receive load, not a "
                    "destination-rank correctness bound. Every sum(masked_m) row is observable.",
                    "The stock wrapper launches T*topk=65,536 CTAs. A bounded candidate "
                    "may use an M*topk CTA pool only if CTAs loop or queue until the full "
                    "device-side route table is drained.",
                ]
        elif fkind == "router_gemm_topk":
            expr = ("BF16xBF16->FP32 GLM router projection hidden[M,6144] @ weight[256,6144].T "
                    "-> sigmoid + correction bias + normalized top-8")
            dims.update(K=s["K"], experts=s["experts"], topk=s["topk"])
            math_notes += [
                "This is the still-open fusion boundary seen on B300 as router_gemm_kernel "
                "followed by _router_triton_kernel.",
                "Top-k IDs are gated exactly. A faster reduced-precision projection that "
                "changes routing is incorrect even when its logits are numerically close.",
            ]
        elif fkind == "post_attn_norm_router":
            expr = ("residual = bf16(hidden + residual) ; "
                    "normed_bf16 = RMSNorm(hidden+residual in pre-round FP32)*weight ; "
                    "BF16xBF16->FP32 router projection -> sigmoid/correction/top-8")
            dims.update(K=s["K"], experts=s["experts"], topk=s["topk"],
                        eps=s["rms_eps"], context_len=s["S"])
            math_notes += [
                "The reference is the exact source-proven sparse-layer sequence: "
                "fused_add_rmsnorm, the production router dispatch (custom dsv3 "
                "kernel at M<=4; nvjet/split-K above M=4), then the production "
                "fused sigmoid/correction/top-k kernel.",
                "Both residual and normalized BF16 are byte-exact observable outputs. "
                "The latter feeds shared and routed expert computation, so a router-only "
                "fusion may not keep it private or omit its store.",
                "FlashInfer reduces RMSNorm from the unrounded FP32 hidden+residual sum "
                "while storing a BF16 residual. Replacing that operation with BF16 GEMM "
                "accumulation followed by a separate RMSNorm changes normalized BF16 and "
                "is outside this contract.",
                "Production nsys at M=16 measures the overlapped norm-through-top-k "
                "boundary at 12.257 us p50 over 27,600 samples; individual kernel sums "
                "must not be used as a fusion ceiling because PDL gaps are negative.",
                "S=32768 records the real fixed-KV/global-BS128 decode lane. This region "
                "does not itself read KV; final promotion still requires paired 8-GPU "
                "nsys and the same unprofiled serving gate.",
                "The Harness times this multi-kernel region through CUDA Graph replay. "
                "Eager host launch gaps made a directly spelled identity candidate look "
                "about 1.12x faster even though all four GPU kernels were identical; "
                "graph replay removes that false headroom.",
            ]
        elif fkind == "router_topk_pad_mask":
            expr = ("sigmoid + correction bias + normalized top-8 over logits[M,256] "
                    "-> set every top-k ID in rows >= num_token_non_padded to -1")
            dims.update(experts=s["experts"], topk=s["topk"], context_len=s["S"])
            math_notes += [
                "The reference is the exact two-kernel production boundary: unified "
                "Triton router followed by mask_topk_ids on a live CUDA int32 scalar.",
                "Weights are intentionally not zeroed in padded rows; only IDs become -1. "
                "A candidate that changes padded weights is outside this contract.",
                "The sweep is the real B300 decode CUDA-graph bucket set. M>1 uses "
                "num_token_non_padded=M-1 to exercise the sentinel store.",
            ]
        elif fkind == "router_topk_deepep_ids":
            expr = ("sigmoid + correction bias + normalized top-8 over logits[M,256] "
                    "-> mask padded IDs -> convert IDs from int32 to DeepEP int64 ABI")
            dims.update(experts=s["experts"], topk=s["topk"], context_len=s["S"])
            math_notes += [
                "The reference is the exact three-kernel production boundary: router, "
                "mask_topk_ids, then topk_ids.to(torch.int64) in DeepEP dispatch_a.",
                "Weights remain FP32 and byte-exact. IDs must be int64, preserve every "
                "valid expert ID, and contain -1 in every padded row.",
                "This task crosses a compute-to-communication ABI boundary; returning "
                "int32 IDs is incorrect even when their values match.",
            ]
        elif fkind == "moe_shared_add_norm_quant":
            expr = ("combined_bf16 = bf16(shared + routed_scale*routed) ; "
                    "residual = combined_bf16 + residual ; "
                    "normed_bf16 = RMSNorm(residual)*weight ; "
                    "(x_fp8,scale) = packed-UE8M0 group quant(normed_bf16)")
            dims.update(hidden=s["hidden"], group=s["group"], context_len=s["S"])
            math_notes += [
                "The reference is the exact three-kernel inter-layer boundary seen "
                "74 times per steady graph replay: scaled shared/routed BF16 add, next-layer "
                "fused add+RMSNorm, then group quant.",
                "The BF16 result of shared+routed_scale*routed is an observable intermediate round. "
                "Computing shared+(routed+residual) or carrying the first sum in FP32 "
                "is incorrect even when real-number algebra is equivalent.",
                "Normalized BF16 is mandatory because the GLM-5.2 DSA indexer consumes "
                "it; FP8 codes and packed UE8M0 scale bytes are separately gated.",
                "This task models the compute seam after communication, not DeepEP "
                "resident wait or the communication kernel itself.",
            ]
        else:
            raise KeyError(f"unknown fusion kind {fkind!r}")
    elif fam == "mla":
        expr = (f"sparse MLA: q[M,{NUM_HEADS},{D_QK}] attends the top-{TOPK} of "
                f"kv[{s['S']},1,{D_QK}] -> out[M,{NUM_HEADS},{D_V}]")
        dims = {"heads": NUM_HEADS, "d_qk": D_QK, "d_v": D_V, "topk": TOPK}
    else:
        expr = (f"indexer logits[M,{s['S']}] = sum_h weights[M,h] * "
                f"(q[M,h,{INDEX_HEAD_DIM}] . k[{s['S']},{INDEX_HEAD_DIM}]),  h={INDEX_N_HEADS}")
        dims = {"heads": INDEX_N_HEADS, "head_dim": INDEX_HEAD_DIM}
        math_notes.append(
            f"`weights` already carries the per-token q_scale and the index softmax_scale "
            f"({INDEX_HEAD_DIM}**-0.5): fp8_mqa_logits takes no separate q scale, and real "
            f"sglang folds them in before the call. Do not apply them again.")

    tensors, tensors_error = None, None
    if device is not None:
        try:
            M0 = s["sweep"][0]
            ins = build_inputs(op, phase, M0, s["S"], device, s["seed"])
            tensors = {"at_M": M0, "read_from": "a real build_inputs() call", "items": []}
            for k, v in ins.items():
                if torch.is_tensor(v):
                    tensors["items"].append({"name": k, "shape": list(v.shape),
                                             "dtype": str(v.dtype).replace("torch.", "")})
                elif not isinstance(v, torch.device):
                    tensors["items"].append({"name": k, "value": v})
        except Exception as e:
            tensors_error = f"{type(e).__name__}: {e}"

    return {
        "schema_version": PROBLEM_SCHEMA_VERSION,
        "generated_by": "testbench/harness/glm52_ops.py:problem() — do not hand-edit",
        "operator": op,
        "phase": phase,
        "label": s["label"],
        "family": fam,
        "model": "GLM-5.2",
        "deployment": s.get("deployment", "B200 DP1/TP1/EP32"),
        "hardware_contract": {
            "required_compute_capability": (
                list(s["required_compute_capability"])
                if s.get("required_compute_capability") is not None
                else None
            ),
        },
        "S": s["S"],
        "seed": s["seed"],

        "math": {"expression": expr, "dims": dims, "notes": math_notes},

        "workload": {
            "axis": "M",
            "sweep": s["sweep"],
            "rule": "every shape must pass correctness; at least one shape must win and none may regress",
        },

        "baseline": {
            "backend": s["backend"],
            "call": f"glm52_ops.reference({op!r}, {phase!r}, inputs)",
            "role": "the correctness oracle AND the latency denominator — the same call, "
                    "on the same frozen inputs, timed under the same protocol",
            "caveat": FUSION_BASELINE_CAVEAT if fam == "fusion" else BASELINE_CAVEAT,
        },

        "contract": {
            "entrypoint": (
                "run(inputs: dict) -> (" + ", ".join(s["required_outputs"]) + ")"
                if fam == "fusion" else "run(inputs: dict) -> output"),
            "where": "candidate.py in this directory, or any file/directory passed to "
                     "--candidate (it may live anywhere; testing a kernel does not "
                     "require editing the task)",
            "inputs_call": f"glm52_ops.build_inputs({op!r}, {phase!r}, M, S, device, seed)",
            "frozen": "the very same dict feeds the reference — do NOT re-quantize, "
                      "re-seed, or rebuild any tensor inside run(), or you measure a "
                      "different problem than the one the gate checked",
            "tensors": tensors,
            "tensors_error": tensors_error,
            "required_outputs": (
                list(s["required_outputs"]) if fam == "fusion" else None),
            "output_buffer": (
                {"key": ({"indexer_k_norm_rope_store": "cache",
                           "moe_swiglu_quant": "down_input/down_scale_storage"}
                          .get(s.get("kind"), "out")),
                 "may_write_in_place": True,
                 "poisoned": "poisoned before run() is called",
                 "why": "reference() writes shared buffers; poisoning prevents a no-op "
                        "candidate from inheriting the oracle answer."}
                if fam == "fusion" and s["has_output_buffer"] else
                {"key": "out",
                 "may_write_in_place": True,
                 "poisoned": "NaN-filled before run() is called",
                 "why": "reference() writes into this shared buffer, so without poisoning "
                        "a candidate whose whole body is `return inputs['out']` inherits "
                        "the reference's answer and scores a perfect match having computed "
                        "nothing. Returning it unwritten now FAILS."}
                if s["has_output_buffer"] else None),
            "accepted_forms": ACCEPTED_CANDIDATE_FORMS,
        },

        "correctness": {
            "output_kind": s["output_kind"],
            "structure": "FlashMLA kernelkit.check_is_allclose; the aggregate is "
                         "deep_gemm.testing.numeric.calc_diff verbatim",
            "layers": [
                {"order": 1, "check": "inf / -inf / nan occupy the same positions in both"},
                {"order": 2,
                 "check": "every element: abs_err < abs_tol OR rel_err < rel_tol",
                 "rel_tol": s["rel_tol"],
                 "abs_tol": f"{s['abs_tol_factor']:.0e} * |ref|.max(), computed per shape",
                 "why_or": "large elements pass on relative error, near-zero elements on "
                           "absolute — neither alone works",
                 "why_derived_abs_tol": "output magnitude spans seven orders across the "
                                        "original leaf ops (dsa_attn 0.285, o_proj 564, index_score "
                                        "1.5e7), so a fixed abs_tol cannot port"},
                {"order": 3,
                 "check": "calc_diff <= diff_tol",
                 "diff_tol": s["diff_tol"],
                 "formula": "||x-y||^2 / (||x||^2 + ||y||^2)",
                 "why": "scale-SENSITIVE, unlike cosine — a uniform k*reference is caught "
                        "here (k=0.5 or 2 both give 0.2)"},
            ],
            "post_timing_recheck": "correctness is re-checked after timing on freshly "
                                   "built inputs from a different seed, to catch input "
                                   "memoization as well as state drift",
            "diagnostics": {
                "cosine": "reported, never gated — it is scale-invariant, so "
                          "reference*k scores 1.000000 for every k and it cannot "
                          "catch the likeliest FP8 bug on its own",
                "best_fit_scale": "least-squares k for candidate ~= k*reference",
                "why": "paired with calc_diff they name the failure: cosine ~1 with a "
                       "large calc_diff is a magnitude error (check the dequant scale, "
                       "the ue8m0 exponent, a dropped 448.0) and best_fit_scale is the "
                       "factor to look for; a low cosine is an algorithm, indexing or "
                       "layout error instead. calc_diff alone cannot tell them apart — "
                       "flipping the output and dividing it by 448 both score ~0.995",
            },
        },

        "performance": {
            "timing": (
                "CUPTI cold-L2 CUDA Graph replay span: reference and candidate are "
                "captured separately, mutable state is restored and L2 is flushed "
                "before each replay outside the measured window, graph output is "
                "correctness-checked, and the first recorded inner sample is discarded"
                if s.get("timing_mode") == "cuda_graph" else
                "CUPTI cold-L2 device-kernel median: inputs cloned per iteration and "
                "L2 flushed before each, both outside the measured window; the "
                "first recorded inner sample is discarded"
            ),
            "why_device_time": "the reward is a hardware-utilisation ratio, so it must be "
                               "paired with device time; a per-call wall-clock timer "
                               "reports ~99us for this op's ~47us kernel, and the "
                               "difference is host dispatch stall",
            "gate": "at least one shape WINS and no shape REGRESSES",
            "shape_verdict": {
                "win": ("p10 of adjacent per-pair (reference/candidate) ratios > "
                        f"{float(s.get('min_speedup', 1.0))}"),
                "regress": "p90 of adjacent per-pair (reference/candidate) ratios < 1.0",
                "neutral": "neither — inside the paired noise band; does not veto the run",
                "unstable": "candidate or reference timing spread remains >1.25x after "
                            "an automatic repeat*3 retry; no performance verdict",
                "why_pairing": "R/C,C/R adjacent pairs cancel the 2.1--4.7x "
                               "op-specific drift that invalidated independent quantiles; "
                               "legacy unpaired estimates remain in result.json for comparison",
                "why_not_all_shapes": "requiring every shape to win is unreachable the "
                                      "moment one shape merely matches — an "
                                      "identical-to-reference candidate measures "
                                      "sp_cons 0.855-0.989, never above 1.0 — so it "
                                      "made per-shape fallback impossible to express",
            },
            "fallback_is_allowed": (
                "run() may branch on the shape and hand the losing shapes to "
                "glm52_ops.reference(op, phase, inputs). That is what SGLang itself "
                "does (deepgemm_w8a8_block_fp8_linear_with_fallback), and it is the "
                "expected answer when a kernel wins in one regime only: the fallback "
                "shapes land as `neutral` and no longer veto the win. Falling back on "
                "EVERY shape scores zero wins and still fails, so this buys nothing "
                "unless something real is gained somewhere. Do the dispatch inside "
                "run() — the harness will not do it for you, because then it would be "
                "measuring a kernel the candidate does not contain."),
            "defaults": {"warmup": 8, "repeat": 10, "iterations": 30},
            "repeat_note": "--repeat 1 is a probe, not a verdict: at 1 the conservative "
                           "margin collapses to the median one and a candidate identical "
                           "to the reference passes a >1.0 gate a good fraction of the time; "
                           "any repeat below 10 or restricted shape sweep is probe-only",
            "reward": "bound-aware roofline utilisation: (flops/latency) / "
                      "min(peak_flops, ai*peak_bw); unclamped, and >1.0 is a hard invalid "
                      "measurement rather than a record",
            "peaks": s.get("peaks", PEAKS),
        },

        "verdict": {
            "exit_0": "correct on every shape, at least one shape wins, and no shape regresses",
            "exit_1": "correct but performance gate not met, probe-only, or unstable no-verdict",
            "exit_2": "incorrect/post-seed failure, or physically invalid reward >1.0",
            "exit_3": "infrastructure error, or task.json disagrees with glm52_ops",
            "terminal_state": {
                "COMPLETE_WIN": "exit 0; correct complete sweep with >=1 win and 0 regressions",
                "NO_WIN_WITH_EVIDENCE": "exit 1; correct complete sweep but every shape is neutral",
                "PARTIAL_OR_REGRESSED_WITH_EVIDENCE": "exit 1; correct complete sweep but at least one shape regressed",
                "PROBE_ONLY_NO_VERDICT": "exit 1; restricted sweep or repeat below 10",
                "UNSTABLE_NO_VERDICT": "exit 1; timing still unstable after repeat*3 retry",
                "INVALID_MEASUREMENT": "exit 2; candidate or reference roofline reward exceeded 1.0",
                "INCORRECT_OR_INCOMPLETE": "exit 2; correctness failed or the unseen-seed post-timing check failed",
            },
        },

        "run": {
            "gate": "./run.sh",
            "describe": "./run.sh --describe        (this text)",
            "describe_json": "./run.sh --describe --json",
            "external_candidate": "./run.sh --candidate PATH",
            "one_shape": "./run.sh --M <M>",
        },
    }


def describe(op: str, phase: str, device=None) -> str:
    """Render problem() as the text an agent or a human reads."""
    p = problem(op, phase, device)
    c, k, f = p["contract"], p["correctness"], p["performance"]
    L = [f"TASK  {p['operator']}/{p['phase']} — {p['label']}",
         f"  {p['model']}, {p['deployment']}.  family={p['family']}  S={p['S']}  seed={p['seed']}",
         "",
         f"  MATH   {p['math']['expression']}"]
    for n in p["math"]["notes"]:
        L += [f"         NOTE {line}" for line in _wrap(n, 66)]
    L += ["",
          f"  WORKLOAD   M in {p['workload']['sweep']}   ({p['workload']['rule']})",
          "",
          f"  BASELINE   {p['baseline']['backend']}",
          f"             {p['baseline']['call']}"]
    L += [f"             {line}" for line in _wrap(p["baseline"]["role"], 64)]
    L += [f"             CAVEAT {line}" if i == 0 else f"                    {line}"
          for i, line in enumerate(_wrap(p["baseline"]["caveat"], 60))]
    L += ["",
          f"  CONTRACT   {c['entrypoint']} — that function is the entire ABI."]
    L += [f"             {line}" for line in _wrap(c["where"], 64)]
    L += [f"             inputs = {c['inputs_call']}"]
    L += [f"             {line}" for line in _wrap(c["frozen"], 64)]
    if c["tensors"]:
        L.append(f"             tensors at M={c['tensors']['at_M']} "
                 f"(read from {c['tensors']['read_from']}):")
        for t in c["tensors"]["items"]:
            if "shape" in t:
                L.append(f"               {t['name']:<18} {str(tuple(t['shape'])):<26} {t['dtype']}")
            else:
                L.append(f"               {t['name']:<18} {t['value']!r}")
    elif c["tensors_error"]:
        L.append(f"             (could not build inputs: {c['tensors_error']})")
    if c["output_buffer"]:
        L.append(f"             inputs['out'] is pre-allocated and MAY be written in place,")
        L.append(f"             but is {c['output_buffer']['poisoned']}: returning it "
                 f"unwritten FAILS.")
    L.append("             accepted candidate forms:")
    for form in c["accepted_forms"]:
        w = _wrap(form, 60)
        L.append(f"               - {w[0]}")
        L += [f"                 {line}" for line in w[1:]]
    L += ["",
          f"  CORRECT    masked by output_kind={k['output_kind']}, then all three, in order"]
    L += [f"             ({line})" for line in _wrap(k["structure"], 62)]
    for lyr in k["layers"]:
        L.append(f"               {lyr['order']}. {lyr['check']}")
        for key in ("rel_tol", "abs_tol", "diff_tol", "formula"):
            if key in lyr:
                L.append(f"                  {key} = {lyr[key]}")
        for key in ("why", "why_or", "why_derived_abs_tol"):
            if key in lyr:
                L += [f"                  {line}" for line in _wrap(lyr[key], 58)]
    L += [f"             {line}" for line in _wrap(k["post_timing_recheck"], 64)]
    L.append("             diagnostics (reported, never gated):")
    L += [f"               {line}" for line in _wrap(k["diagnostics"]["why"], 60)]
    L += ["", f"  FAST       {f['timing'].split(':')[0]}"]
    L += [f"             gate: {f['gate']}"]
    sv = f["shape_verdict"]
    for key in ("win", "regress", "neutral"):
        L += [f"               {key:<8} {line}" if i == 0 else f"                        {line}"
              for i, line in enumerate(_wrap(sv[key], 54))]
    L += [f"             {line}" for line in _wrap(f["fallback_is_allowed"], 64)]
    L += [f"             defaults: " + ", ".join(f"{a}={b}" for a, b in f["defaults"].items())]
    L += ["",
          "  RUN        ./run.sh                        the gate",
          "             ./run.sh --describe [--json]    this text, or it as JSON",
          "             ./run.sh --candidate PATH       any .py/dir defining run(inputs),",
          "                                             from anywhere — no task edit needed",
          "             ./run.sh --M <M>                one shape",
          "             exit 0=correct+fast  1=correct  2=wrong  3=infra/contract",
          ]
    return "\n".join(L)


def _wrap(text: str, width: int) -> list[str]:
    import textwrap
    return textwrap.wrap(text, width) or [""]
