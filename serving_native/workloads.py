"""Fixed GLM-5.2 Blackwell serving workloads.

This suite intentionally does not reuse ``testbench/harness/glm52_ops.py``.
That file is the frozen synthetic oracle.  The workloads below are tied to the
verified B200 TP8/DP8/DeepEP deployment lane, plus explicitly named B300 lanes,
and name the production SGLang callable that the reference invokes.  Hardware
contracts are never silently shared across physical expert-slab layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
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
    kv_cache_dependency: str = "not-in-leaf-abi"
    context_contract: dict[str, Any] = field(default_factory=dict)
    target_hardware: str = "NVIDIA B200 production lane"
    required_compute_capability: tuple[int, int] | None = None
    deployment_contract: dict[str, Any] = field(default_factory=dict)

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


_COMMON = dict(hidden=6144, experts=256, topk=8)
_DECODE_M_BUCKETS = (16, 32)
# Exact full-graph capture list from the fixed-KV B300 server with
# ``--cuda-graph-max-bs-decode 16``.  M16 is the steady global-BS128 bucket;
# the smaller buckets are real tail/padding captures, not synthetic shapes.
_B300_CAPTURED_DECODE_M_BUCKETS = (1, 2, 4, 8, 12, 16)


WORKLOADS: dict[str, Workload] = {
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
        kv_cache_dependency="direct-paged-kv",
        context_contract={
            "coverage": "decode-sparse-attention-leaf-only",
            "logical_context_param": "context",
            "ragged_context_param": "context_lengths",
            "runtime_override": "--kv-context or --kv-contexts",
            "production_distribution_verified": False,
            "incremental_prefill_covered": False,
            "not_covered": [
                "full-context DSA indexer scoring",
                "top-k/page-table transform",
                "scheduler and global KV-memory pressure",
            ],
        },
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


def _add_b300_moe_decode_bucket(m: int) -> None:
    """Add the traced B300 EP8 MoE region without rewriting the B200 lane."""

    experts_per_rank = 32
    topk = _COMMON["topk"]
    moe = dict(
        decode_m=m,
        experts_per_rank=experts_per_rank,
        # DeepEP exports 1024 dispatch tokens/rank; the local expert-major slab
        # spans EP8 ranks, so production materializes T=1024*8=8192 rows.
        expert_slab=8192,
        # Production derives the per-local-expert compile-time expectation from
        # all EP8 senders, not from this rank's source tokens alone.
        # Match _DeepEPDispatcherImplLowLatency exactly.  Production adds E,
        # rather than E-1, so an exactly divisible mean keeps one extra row.
        expected_m=(m * 8 * topk + _COMMON["experts"])
        // _COMMON["experts"],
        valid_assignments=m * topk,
        source_assignments=m * topk,
        route_profile="source_balanced_proxy",
        route_distribution="multinomial",
        group_size=128,
        topk=topk,
    )
    grouped_symbol = (
        "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
        "grouped_gemm_nt_f8f8bf16_masked"
    )
    deployment = {
        "topology": "TP8/DP8/EP8",
        "deepep_mode": "AUTO decode -> low latency",
        "max_dispatch_tokens_per_rank": 1024,
        "kv_context": 32768,
        "global_batch": m * 8,
        "trace": (
            "/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/"
            "nsys_s32768_decode_winners_20260730T182858Z/winners_r1.sqlite"
        ),
    }
    for base, family, params, symbol, notes in (
        (
            "b300_moe_w13_grouped_decode",
            "moe_grouped_masked",
            dict(**moe, k=6144, n=4096),
            grouped_symbol,
            "Traced B300 W13 denominator with the physical T=8192 expert slab.",
        ),
        (
            "b300_moe_swiglu_quant_decode",
            "moe_swiglu_quant",
            dict(**moe, gate_up=4096),
            "sglang.srt.layers.moe.moe_runner.deep_gemm._varlen_deep_gemm_silu_mul_quant",
            (
                "Source-balanced B300 SwiGLU+quant proxy: stock grid is "
                "T*topk=65,536. M*topk is not a destination-rank bound."
            ),
        ),
        (
            "b300_moe_w2_grouped_decode",
            "moe_grouped_masked",
            dict(**moe, k=2048, n=6144),
            grouped_symbol,
            "Traced B300 W2 denominator with the physical T=8192 expert slab.",
        ),
    ):
        name = f"{base}_m{m}"
        WORKLOADS[name] = Workload(
            name,
            family,
            "decode",
            1,
            symbol,
            params,
            notes,
            target_hardware="NVIDIA B300 SXM6 AC",
            required_compute_capability=(10, 3),
            deployment_contract=dict(deployment),
        )

    swiglu_symbol = (
        "sglang.srt.layers.moe.moe_runner.deep_gemm."
        "_varlen_deep_gemm_silu_mul_quant"
    )
    observed_assignments = (m * topk * 143 + 127) // 128
    for profile, assignments, distribution, notes in (
        (
            "ep_skew",
            observed_assignments,
            "multinomial",
            "Observed destination-rank skew; M16 receives 143 assignments.",
        ),
        (
            "ep_hotspot",
            m * topk * 8,
            "single_expert",
            "EP8 route-completeness stress; one local expert receives all work.",
        ),
    ):
        profile_params = {
            **moe,
            "gate_up": 4096,
            "valid_assignments": assignments,
            "route_profile": profile,
            "route_distribution": distribution,
        }
        name = f"b300_moe_swiglu_quant_{profile}_decode_m{m}"
        WORKLOADS[name] = Workload(
            name,
            "moe_swiglu_quant",
            "decode",
            1,
            swiglu_symbol,
            profile_params,
            notes,
            target_hardware="NVIDIA B300 SXM6 AC",
            required_compute_capability=(10, 3),
            deployment_contract=dict(deployment),
        )


# The paired trace observes steady M16 plus an M1 tail, while the same production
# server captures every bucket below.  Keep each callable independently runnable:
# alignment/kernel policy is accepted per M and must not inherit M16's verdict.
for _decode_m in _B300_CAPTURED_DECODE_M_BUCKETS:
    _add_b300_moe_decode_bucket(_decode_m)


def _add_b300_deepep_decode_bucket(m: int) -> None:
    """Add the exact B300 DeepEP-LL capacity seen around the MoE region."""

    params = dict(
        local_tokens=m,
        # This is the production buffer contract, not the M-sized live payload.
        # Keeping 1024 here is important for allocation, signaling and overlap.
        max_dispatch_tokens=1024,
        hidden=_COMMON["hidden"],
        experts=_COMMON["experts"],
        topk=_COMMON["topk"],
    )
    deployment = {
        "topology": "TP8/DP8/EP8",
        "deepep_mode": "low_latency",
        "max_dispatch_tokens_per_rank": 1024,
        "kv_context": 32768,
        "global_batch": m * 8,
        "decode_window_kernel_time_share_pct": 17.07,
        "dispatch_start_skew_p50_us": 4.784,
        "dispatch_start_skew_p99_us": 280.974,
        "trace": (
            "/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/"
            "nsys_moe_swiglu_paired_20260802a/decode_bottlenecks.json"
        ),
    }
    for base, family, symbol, notes in (
        (
            "b300_deepep_ll_dispatch_decode",
            "deepep_ll_dispatch",
            "deep_ep.Buffer.low_latency_dispatch",
            (
                "B300 production-capacity low-latency dispatch; measure rank-max "
                "latency and preserve the 1024-token/rank buffer contract."
            ),
        ),
        (
            "b300_deepep_ll_combine_decode",
            "deepep_ll_combine",
            "deep_ep.Buffer.low_latency_combine",
            (
                "B300 production-capacity low-latency combine using a handle "
                "created by the exact matching dispatch path."
            ),
        ),
    ):
        name = f"{base}_m{m}"
        WORKLOADS[name] = Workload(
            name,
            family,
            "decode",
            8,
            symbol,
            dict(params),
            notes,
            kv_cache_dependency="indirect-through-active-shape-and-overlap",
            context_contract={
                "coverage": "fixed-kv-decode-communication-leaf",
                "kv_context": 32768,
                "local_decode_m": m,
                "not_covered": [
                    "scheduler arrival skew",
                    "attention and GEMM overlap",
                    "incremental-prefill normal-mode traffic",
                ],
            },
            target_hardware="NVIDIA B300 SXM6 AC",
            required_compute_capability=(10, 3),
            deployment_contract=dict(deployment),
        )


# M16 is the balanced steady-state bucket behind the paired rank-skew evidence.
# Add asymmetric/tail or incremental-prefill lanes only after their rank-local
# token vectors are captured; a symmetric M1 torchrun would not reproduce them.
_add_b300_deepep_decode_bucket(16)


WORKLOADS["b300_moe_w2_deepep_ll_combine_decode_m16"] = Workload(
    "b300_moe_w2_deepep_ll_combine_decode_m16",
    "moe_w2_deepep_ll_combine",
    "decode",
    8,
    (
        "sglang.srt.layers.deep_gemm_wrapper.entrypoint."
        "grouped_gemm_nt_f8f8bf16_masked -> "
        "deep_ep.Buffer.low_latency_combine"
    ),
    dict(
        local_tokens=16,
        max_dispatch_tokens=1024,
        hidden=_COMMON["hidden"],
        experts=_COMMON["experts"],
        experts_per_rank=32,
        expert_slab=8192,
        expected_m=4,
        topk=_COMMON["topk"],
        k=2048,
        n=6144,
    ),
    (
        "B300 W2-to-DeepEP-LL containing region. The candidate may write W2 "
        "directly into DeepEP's registered next-combine buffer and request "
        "zero-copy combine; every other semantic remains the stock path."
    ),
    kv_cache_dependency="indirect-through-active-shape-and-overlap",
    context_contract={
        "coverage": "fixed-kv-decode-w2-combine-region",
        "kv_context": 32768,
        "local_decode_m": 16,
        "not_covered": [
            "incremental-prefill normal-mode combine",
            "scheduler arrival skew before W2",
        ],
    },
    target_hardware="NVIDIA B300 SXM6 AC",
    required_compute_capability=(10, 3),
    deployment_contract={
        "topology": "TP8/DP8/EP8",
        "deepep_mode": "low_latency",
        "max_dispatch_tokens_per_rank": 1024,
        "kv_context": 32768,
        "global_batch": 128,
        "trace": (
            "/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/"
            "nsys_moe_swiglu_graph_buckets_paired_20260802d/"
            "decode_bottlenecks.json"
        ),
    },
)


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


def with_kv_contexts(workload: Workload, context_lengths: list[int]) -> Workload:
    """Return a DSA decode workload with explicit logical KV lengths.

    A single value is broadcast across the fixed decode batch.  A ragged vector
    must have exactly one value per request; silently cycling a short vector would
    manufacture a batch distribution that was never observed in production.
    """
    if workload.family != "dsa_trtllm":
        raise ValueError(
            f"{workload.name} does not consume KV cache in its leaf ABI; "
            "measure its context-conditioned contribution at region/end-to-end scope"
        )
    if not context_lengths or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in context_lengths
    ):
        raise ValueError("KV context lengths must be positive integers")

    batch = int(workload.params["batch"])
    if len(context_lengths) == 1:
        resolved = context_lengths * batch
    elif len(context_lengths) == batch:
        resolved = list(context_lengths)
    else:
        raise ValueError(
            f"{workload.name} fixes batch={batch}; provide one KV length to broadcast "
            f"or exactly {batch} comma-separated lengths, got {len(context_lengths)}"
        )

    params = dict(workload.params)
    params["context"] = max(resolved)
    params["context_lengths"] = resolved
    return replace(workload, params=params)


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
        "kv_cache_dependency": workload.kv_cache_dependency,
        "context_contract": dict(workload.context_contract),
        "target_hardware": workload.target_hardware,
        "required_compute_capability": (
            list(workload.required_compute_capability)
            if workload.required_compute_capability is not None
            else None
        ),
        "deployment_contract": dict(workload.deployment_contract),
    }
