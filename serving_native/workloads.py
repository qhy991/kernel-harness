"""Fixed GLM-5.2/B200 serving workloads.

This suite intentionally does not reuse ``testbench/harness/glm52_ops.py``.
That file is the frozen synthetic oracle.  The workloads below are tied to the
verified B200 TP8/DP8/DeepEP deployment lane and name the production SGLang
callable that the reference invokes.
"""

# The registry consistently uses dict(...) for compact keyword-shaped tensor
# metadata; preserve that established generated-description style.
# ruff: noqa: C408

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Workload:
    name: str
    family: str
    phase: str
    world_size: int
    source_symbol: str
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    execution_modes: tuple[str, ...] = ("eager",)

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


_COMMON = dict(hidden=6144, experts=256, topk=8)
_DECODE_M_BUCKETS = (16, 32)


WORKLOADS: dict[str, Workload] = {
    "linear_attn_o_prefill_m4096": Workload(
        "linear_attn_o_prefill_m4096",
        "packed_fp8_gemm",
        "prefill",
        1,
        (
            "sglang.kernels.ops.quantization.fp8_kernel."
            "w8a8_block_fp8_matmul_deepgemm"
        ),
        dict(m=4096, n=6144, k=16384),
        (
            "DP8 attention O projection at the balanced local prefill bucket; "
            "packed int32 UE8M0 activation and weight scales."
        ),
        ("eager",),
    ),
    "dp_allgather_prefill": Workload(
        "dp_allgather_prefill",
        "allgather",
        "prefill",
        8,
        "sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather_into_tensor",
        dict(local_tokens=4096, hidden=_COMMON["hidden"], dtype="bfloat16"),
        "TP8/DP8 balanced chunked prefill: 4096 local rows -> 32768 global rows.",
    ),
    # DeepEP AUTO resolves extend/prefill to normal and decode to low latency.
    "deepep_normal_dispatch_prefill": Workload(
        "deepep_normal_dispatch_prefill",
        "deepep_normal_dispatch",
        "prefill",
        8,
        "deep_ep.Buffer.get_dispatch_layout + deep_ep.Buffer.dispatch",
        dict(
            local_tokens=4096,
            max_dispatch_tokens=128,
            hidden=_COMMON["hidden"],
            experts=_COMMON["experts"],
            topk=_COMMON["topk"],
        ),
        "Communication-stage ABI after SGLang FP8 group quantization.",
    ),
    "deepep_normal_combine_prefill": Workload(
        "deepep_normal_combine_prefill",
        "deepep_normal_combine",
        "prefill",
        8,
        "deep_ep.Buffer.combine",
        dict(
            local_tokens=4096,
            max_dispatch_tokens=128,
            hidden=_COMMON["hidden"],
            experts=_COMMON["experts"],
            topk=_COMMON["topk"],
        ),
        "Normal DeepEP combine with a handle produced by the exact dispatch path.",
    ),
}


def _add_decode_bucket(m: int) -> None:
    """Add the two production CUDA-graph decode buckets (M=16 and M=32)."""
    suffix = f"m{m}"
    packed_symbol = (
        "sglang.kernels.ops.quantization.fp8_kernel."
        "w8a8_block_fp8_matmul_deepgemm"
    )
    linear_specs = {
        "linear_fused_qkv_a_decode": (
            2624,
            6144,
            "Replicated fused_qkv_a_proj_with_mqa; packed int32 UE8M0 scales.",
        ),
        "linear_attn_q_b_decode": (
            16384,
            2048,
            "DP-attention Q-B uses all 64 heads on each rank.",
        ),
        "linear_attn_o_decode": (
            6144,
            16384,
            "DP-attention O projection with production packed-scale ABI.",
        ),
        "linear_indexer_wq_b_decode": (
            4096,
            2048,
            "Real DSA indexer.wq_b; distinct from self_attn.q_b_proj.",
        ),
    }
    for base, (n, k, notes) in linear_specs.items():
        name = f"{base}_{suffix}"
        WORKLOADS[name] = Workload(
            name,
            "packed_fp8_gemm",
            "decode",
            1,
            packed_symbol,
            dict(m=m, n=n, k=k),
            notes,
            (
                ("eager", "cuda_graph")
                if base == "linear_attn_o_decode"
                else ("eager",)
            ),
        )

    # Task 06 keeps the four required timing boundaries separate.  They share
    # one exact standalone shared-expert identity and production packed-scale
    # ABI; only the caller boundary differs.
    shared_gate_up = dict(
        m=m,
        n=4096,
        k=6144,
        fused_n=2048,
        block_size=[128, 128],
        layer_kind="standalone_shared_expert",
        weight_identity="glm52_shared_expert_merged_gate_up",
        weight_order=["gate", "up"],
        semantic_mode="standalone_gate_up_swiglu",
        fused_shared_mode=False,
        stream_contract="caller_current_stream",
        overlap_contract="no_internal_overlap_arguments",
        activation="silu",
        activation_clamp=None,
        activation_alpha=None,
    )
    for base, boundary, source_symbol, notes in (
        (
            "shared_gate_up_leaf_decode",
            "prequant_gate_up_leaf",
            "deep_gemm.fp8_gemm_nt",
            (
                "Task-06 B1 leaf: packed FP8 gate-up GEMM into caller-owned "
                "BF16 [M,4096]."
            ),
        ),
        (
            "shared_gate_up_apply_decode",
            "bf16_gate_up_apply",
            (
                "sglang.srt.layers.quantization.fp8_utils."
                "deepgemm_w8a8_block_fp8_linear_with_fallback"
            ),
            (
                "Task-06 B1 production apply boundary: stock BF16 caller "
                "quantization plus packed-scale gate-up GEMM."
            ),
        ),
        (
            "shared_gate_up_swiglu_decode",
            "prequant_gate_up_swiglu",
            "deep_gemm.fp8_gemm_nt -> sgl_kernel.silu_and_mul",
            (
                "Task-06 B2 enlarged prequantized denominator: stock gate-up "
                "GEMM plus stock SwiGLU, never GEMM alone."
            ),
        ),
        (
            "shared_expert_prefix_decode",
            "bf16_standalone_shared_prefix",
            (
                "sglang.srt.layers.quantization.fp8_utils."
                "deepgemm_w8a8_block_fp8_linear_with_fallback -> "
                "sgl_kernel.silu_and_mul"
            ),
            (
                "Task-06 standalone shared-expert BF16-caller prefix through "
                "SwiGLU; early-dense, routed and fused-shared modes excluded."
            ),
        ),
    ):
        name = f"{base}_{suffix}"
        WORKLOADS[name] = Workload(
            name,
            "shared_gate_up",
            "decode",
            1,
            source_symbol,
            dict(**shared_gate_up, boundary=boundary),
            notes,
            ("eager", "cuda_graph"),
        )

    # Task 07 isolates only the standalone shared expert's down projection.
    # These five boundaries keep the production BF16 -> packed FP8 path and
    # progressively restore RowParallelLinear, the unchanged gate-up/SwiGLU
    # prefix, and the reached alternate-stream merge topology.
    shared_down = dict(
        m=m,
        n=6144,
        k=2048,
        hidden=6144,
        gate_up_n=4096,
        block_size=[128, 128],
        layer_kind="standalone_shared_expert",
        layer_prefix="sparse_layer.mlp.shared_experts",
        weight_identity="glm52_shared_expert_down_proj",
        gate_up_weight_identity="glm52_shared_expert_merged_gate_up",
        weight_order=["gate", "up"],
        semantic_mode="standalone_shared_down",
        fused_shared_mode=False,
        early_dense_mode=False,
        routed_expert_mode=False,
        shared_expert_tp1=True,
        bias=False,
        lora=False,
        activation="silu",
        activation_clamp=None,
        activation_alpha=None,
        output_ownership="caller_owned_bf16",
        acceptance_topology="external_tp8_dp8_ep8_checkpoint_lane",
    )
    for base, boundary, source_symbol, stream_topology, notes in (
        (
            "shared_down_leaf_decode",
            "prequant_down_leaf",
            "deep_gemm.fp8_gemm_nt",
            "caller_current_stream",
            (
                "Task-07 packed leaf: FP8 E4M3 plus packed-int32 UE8M0 "
                "directly into caller-owned BF16 [M,6144]."
            ),
        ),
        (
            "shared_down_apply_decode",
            "bf16_down_apply",
            (
                "sglang.srt.layers.quantization.fp8_utils."
                "deepgemm_w8a8_block_fp8_linear_with_fallback"
            ),
            "caller_current_stream",
            (
                "Task-07 BF16 Fp8LinearMethod.apply boundary with the stock "
                "K128 quantizer and only the down GEMM substituted."
            ),
        ),
        (
            "shared_down_proj_decode",
            "bf16_row_parallel_down_proj",
            (
                "sglang.srt.layers.linear.RowParallelLinear.forward -> "
                "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply"
            ),
            "caller_current_stream",
            (
                "Task-07 standalone shared down_proj boundary; TP1 has no "
                "post-projection all-reduce and returns BF16 [M,6144]."
            ),
        ),
        (
            "shared_expert_block_decode",
            "bf16_standalone_shared_block",
            (
                "sglang.srt.models.deepseek_v2.DeepseekV2MLP.forward: "
                "gate_up_proj -> SiluAndMul -> down_proj"
            ),
            "caller_current_stream",
            (
                "Whole standalone shared-expert block with stock gate-up and "
                "stock SwiGLU; only down_proj's packed GEMM is substituted."
            ),
        ),
        (
            "shared_expert_overlap_decode",
            "bf16_standalone_shared_overlap_merge",
            (
                "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_deepep: "
                "alt_stream shared_experts -> wait_event -> shared.add_(routed)"
            ),
            "production_alt_stream_fork_join_and_shared_owned_merge",
            (
                "Local reached alternate-stream/merge critical path. The "
                "checkpoint-backed TP8/DP8/EP8 acceptance lane remains "
                "external and is not inferred from this one-GPU workload."
            ),
        ),
    ):
        name = f"{base}_{suffix}"
        WORKLOADS[name] = Workload(
            name,
            "shared_down",
            "decode",
            1,
            source_symbol,
            dict(
                **shared_down,
                boundary=boundary,
                stream_topology=stream_topology,
            ),
            notes,
            ("eager", "cuda_graph"),
        )

    name = f"indexer_wk_weights_decode_{suffix}"
    WORKLOADS[name] = Workload(
        name,
        "bf16_linear",
        "decode",
        1,
        (
            "sglang.srt.layers.quantization.unquant."
            "UnquantizedLinearMethod.apply -> torch.nn.functional.linear"
        ),
        dict(m=m, n=160, k=6144),
        "Default fused BF16 wk_weights_proj: key[128] + weights[32].",
    )

    # DeepEP-LL allocates 128 tokens/rank * EP8 = 1024 rows per local expert.
    # With M tokens on every rank, this EP rank receives M*topk assignments in
    # expectation and SGLang selects expected_m=ceil(M*EP*topk/experts).
    moe = dict(
        decode_m=m,
        experts_per_rank=32,
        expert_slab=1024,
        expected_m=(m * 8 * _COMMON["topk"] + _COMMON["experts"] - 1)
        // _COMMON["experts"],
        valid_assignments=m * _COMMON["topk"],
        group_size=128,
        topk=_COMMON["topk"],
    )
    grouped_symbol = (
        "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
        "grouped_gemm_nt_f8f8bf16_masked"
    )
    for base, family, params, symbol, notes in (
        (
            "moe_w13_grouped_decode",
            "moe_grouped_masked",
            dict(**moe, k=6144, n=4096),
            grouped_symbol,
            "Real fused W13 grouped GEMM after DeepEP low-latency dispatch.",
        ),
        (
            "moe_swiglu_quant_decode",
            "moe_swiglu_quant",
            dict(**moe, gate_up=4096),
            "sglang.srt.layers.moe.moe_runner.deep_gemm._varlen_deep_gemm_silu_mul_quant",
            "Real fused SwiGLU+quant stage between W13 and W2.",
        ),
        (
            "moe_w2_grouped_decode",
            "moe_grouped_masked",
            dict(**moe, k=2048, n=6144),
            grouped_symbol,
            "Real W2 grouped GEMM before DeepEP low-latency combine.",
        ),
    ):
        name = f"{base}_{suffix}"
        WORKLOADS[name] = Workload(
            name, family, "decode", 1, symbol, params, notes
        )

    name = f"dsa_trtllm_decode_{suffix}"
    WORKLOADS[name] = Workload(
        name,
        "dsa_trtllm",
        "decode",
        1,
        "flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla",
        dict(
            batch=m,
            heads=64,
            head_dim=576,
            context=8192,
            sparse_topk=2048,
            page_size=64,
        ),
        "Blackwell FP8-KV production backend (trtllm-gen), not flash_mla_sparse_fwd.",
    )

    name = f"dp_allgather_decode_{suffix}"
    WORKLOADS[name] = Workload(
        name,
        "allgather",
        "decode",
        8,
        "sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather_into_tensor",
        dict(local_tokens=m, hidden=_COMMON["hidden"], dtype="bfloat16"),
        f"TP8/DP8 decode bucket: {m} local rows -> {m * 8} gathered rows.",
    )

    deepep_params = dict(
        local_tokens=m,
        max_dispatch_tokens=128,
        hidden=_COMMON["hidden"],
        experts=_COMMON["experts"],
        topk=_COMMON["topk"],
    )
    for base, family, symbol, notes in (
        (
            "deepep_ll_dispatch_decode",
            "deepep_ll_dispatch",
            "deep_ep.Buffer.low_latency_dispatch",
            "DeepEP AUTO decode dispatch with FP8/packed UE8M0.",
        ),
        (
            "deepep_ll_combine_decode",
            "deepep_ll_combine",
            "deep_ep.Buffer.low_latency_combine",
            "DeepEP AUTO decode combine using the dispatch-produced handle.",
        ),
    ):
        name = f"{base}_{suffix}"
        WORKLOADS[name] = Workload(
            name, family, "decode", 8, symbol, dict(deepep_params), notes
        )


for _decode_m in _DECODE_M_BUCKETS:
    _add_decode_bucket(_decode_m)


def _add_four_gpu_lane() -> None:
    """Add a TP4/DP4/EP4 lane without changing the production TP8 lane."""
    world_size = 4
    prefill_local_tokens = 8192

    for collective, family, symbol in (
        (
            "allgather",
            "allgather",
            "sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather_into_tensor",
        ),
        (
            "allreduce",
            "allreduce",
            "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
        ),
    ):
        name = f"tp4_{collective}_prefill"
        WORKLOADS[name] = Workload(
            name,
            family,
            "prefill",
            world_size,
            symbol,
            dict(
                local_tokens=prefill_local_tokens,
                hidden=_COMMON["hidden"],
                dtype="bfloat16",
            ),
            "TP4/DP4 balanced 32768-token prefill lane.",
        )

    deepep_prefill = dict(
        local_tokens=prefill_local_tokens,
        max_dispatch_tokens=128,
        hidden=_COMMON["hidden"],
        experts=_COMMON["experts"],
        topk=_COMMON["topk"],
    )
    for base, family, symbol, notes in (
        (
            "ep4_deepep_normal_dispatch_prefill",
            "deepep_normal_dispatch",
            "deep_ep.Buffer.get_dispatch_layout + deep_ep.Buffer.dispatch",
            "EP4 normal dispatch; 64 local experts per rank.",
        ),
        (
            "ep4_deepep_normal_combine_prefill",
            "deepep_normal_combine",
            "deep_ep.Buffer.combine",
            "EP4 normal combine using the exact dispatch-produced handle.",
        ),
    ):
        WORKLOADS[base] = Workload(
            base,
            family,
            "prefill",
            world_size,
            symbol,
            dict(deepep_prefill),
            notes,
        )

    for m in _DECODE_M_BUCKETS:
        suffix = f"m{m}"
        for collective, family, symbol in (
            (
                "allgather",
                "allgather",
                "sglang.srt.distributed.parallel_state.GroupCoordinator.all_gather_into_tensor",
            ),
            (
                "allreduce",
                "allreduce",
                "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
            ),
        ):
            name = f"tp4_{collective}_decode_{suffix}"
            detail = (
                f"gathered rows={m * world_size}."
                if family == "allgather"
                else "sum reduction."
            )
            WORKLOADS[name] = Workload(
                name,
                family,
                "decode",
                world_size,
                symbol,
                dict(local_tokens=m, hidden=_COMMON["hidden"], dtype="bfloat16"),
                f"TP4/DP4 decode bucket: local M={m}; {detail}",
            )

        deepep_decode = dict(
            local_tokens=m,
            max_dispatch_tokens=128,
            hidden=_COMMON["hidden"],
            experts=_COMMON["experts"],
            topk=_COMMON["topk"],
        )
        for base, family, symbol, notes in (
            (
                "ep4_deepep_ll_dispatch_decode",
                "deepep_ll_dispatch",
                "deep_ep.Buffer.low_latency_dispatch",
                "EP4 low-latency dispatch with FP8/packed UE8M0.",
            ),
            (
                "ep4_deepep_ll_combine_decode",
                "deepep_ll_combine",
                "deep_ep.Buffer.low_latency_combine",
                "EP4 low-latency combine using the dispatch-produced handle.",
            ),
        ):
            name = f"{base}_{suffix}"
            WORKLOADS[name] = Workload(
                name,
                family,
                "decode",
                world_size,
                symbol,
                dict(deepep_decode),
                notes,
            )


_add_four_gpu_lane()


def get_workload(name: str) -> Workload:
    try:
        return WORKLOADS[name]
    except KeyError as exc:
        raise KeyError(f"unknown workload {name!r}; choose from: {', '.join(WORKLOADS)}") from exc


def as_dict(workload: Workload) -> dict[str, Any]:
    return {
        "name": workload.name,
        "family": workload.family,
        "phase": workload.phase,
        "world_size": workload.world_size,
        "distributed": workload.distributed,
        "source_symbol": workload.source_symbol,
        "params": dict(workload.params),
        "notes": workload.notes,
        "execution_modes": list(workload.execution_modes),
    }
