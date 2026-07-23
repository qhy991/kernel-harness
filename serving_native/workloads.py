"""Fixed GLM-5.2/B200 serving workloads.

This suite intentionally does not reuse ``testbench/harness/glm52_ops.py``.
That file is the frozen synthetic oracle.  The workloads below are tied to the
verified B200 TP8/DP8/DeepEP deployment lane and name the production SGLang
callable that the reference invokes.
"""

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

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


_COMMON = dict(hidden=6144, experts=256, topk=8)
_DECODE_M_BUCKETS = (16, 32)
_INDEXER_MIXED_EXTEND_LENS = [
    64,
    64,
    128,
    128,
    192,
    192,
    256,
    256,
    256,
    256,
    384,
    384,
    384,
    384,
    384,
    384,
]
_INDEXER_MIXED_SEQ_LENS = [
    2048,
    2048,
    4096,
    4096,
    8192,
    8192,
    8192,
    8192,
    16384,
    16384,
    16384,
    16384,
    32768,
    32768,
    32768,
    32768,
]


WORKLOADS: dict[str, Workload] = {
    "indexer_score_prefill_m4096": Workload(
        "indexer_score_prefill_m4096",
        "indexer_score_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_ragged "
            "-> deep_gemm.fp8_mqa_logits "
            "-> sgl_kernel.fast_topk_transform_fused"
        ),
        dict(
            extend_lens=[512] * 8,
            seq_lens=[8192] * 8,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Official balanced TP8/DP8 prefill lane: local M=4096, eight local "
            "requests, K=65536; normally below the B200 logits-memory guard."
        ),
    ),
    "indexer_score_prefill_m4096_c256": Workload(
        "indexer_score_prefill_m4096_c256",
        "indexer_score_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_ragged "
            "-> deep_gemm.fp8_mqa_logits "
            "-> sgl_kernel.fast_topk_transform_fused"
        ),
        dict(
            extend_lens=[128] * 32,
            seq_lens=[8192] * 32,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Same local M=4096 at the official max-running-requests=256 "
            "global concurrency (32 requests per DP rank); K=262144 and the "
            "production memory guard chunks dense logits."
        ),
    ),
    "indexer_score_prefill_m4096_mixed": Workload(
        "indexer_score_prefill_m4096_mixed",
        "indexer_score_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_ragged "
            "-> deep_gemm.fp8_mqa_logits "
            "-> sgl_kernel.fast_topk_transform_fused"
        ),
        dict(
            extend_lens=_INDEXER_MIXED_EXTEND_LENS.copy(),
            seq_lens=_INDEXER_MIXED_SEQ_LENS.copy(),
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Local M=4096 with mixed request progress and contexts from 2K "
            "through 32K; K=241664 exercises nonuniform ks/ke and chunking."
        ),
    ),
    "tp4_indexer_score_prefill_m4096_c256_diagnostic": Workload(
        "tp4_indexer_score_prefill_m4096_c256_diagnostic",
        "indexer_score_prefill",
        "prefill",
        4,
        (
            "four-rank diagnostic: "
            "sglang.srt.layers.attention.dsa.dsa_indexer."
            "Indexer._get_topk_ragged -> deep_gemm.fp8_mqa_logits "
            "-> sgl_kernel.fast_topk_transform_fused"
        ),
        dict(
            extend_lens=[128] * 32,
            seq_lens=[8192] * 32,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Independent four-GPU diagnostic: replicate the production local "
            "c256 ABI on every rank and gate on maximum rank latency. This is "
            "not the official TP8/DP8/EP8 model-server acceptance lane."
        ),
    ),
    "indexer_complete_prefill_m4096": Workload(
        "indexer_complete_prefill_m4096",
        "indexer_complete_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer."
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=[512] * 8,
            seq_lens=[8192] * 8,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        "Complete fused indexer region for the official local-M4096 point.",
    ),
    "indexer_complete_prefill_m4096_c256": Workload(
        "indexer_complete_prefill_m4096_c256",
        "indexer_complete_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer."
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=[128] * 32,
            seq_lens=[8192] * 32,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        "Complete fused indexer region at global concurrency 256 / local 32.",
    ),
    "indexer_complete_prefill_m4096_mixed": Workload(
        "indexer_complete_prefill_m4096_mixed",
        "indexer_complete_prefill",
        "prefill",
        1,
        (
            "sglang.srt.layers.attention.dsa.dsa_indexer."
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=_INDEXER_MIXED_EXTEND_LENS.copy(),
            seq_lens=_INDEXER_MIXED_SEQ_LENS.copy(),
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        "Complete fused indexer region for the fixed mixed-context distribution.",
    ),
    "indexer_graph_split_prefill_m4096": Workload(
        "indexer_graph_split_prefill_m4096",
        "indexer_graph_split_prefill",
        "prefill",
        1,
        (
            "sglang.pcg_dsa_indexer_prefill_split -> "
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=[512] * 8,
            seq_lens=[8192] * 8,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Exact mutating PCG/BCG eager split-op contract for the official "
            "local-M4096 point; single-stream preparation between graph segments."
        ),
    ),
    "indexer_graph_split_prefill_m4096_c256": Workload(
        "indexer_graph_split_prefill_m4096_c256",
        "indexer_graph_split_prefill",
        "prefill",
        1,
        (
            "sglang.pcg_dsa_indexer_prefill_split -> "
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=[128] * 32,
            seq_lens=[8192] * 32,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Exact mutating PCG/BCG eager split-op contract at global "
            "concurrency 256 / local 32, including logits chunking."
        ),
    ),
    "indexer_graph_split_prefill_m4096_mixed": Workload(
        "indexer_graph_split_prefill_m4096_mixed",
        "indexer_graph_split_prefill",
        "prefill",
        1,
        (
            "sglang.pcg_dsa_indexer_prefill_split -> "
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged"
        ),
        dict(
            extend_lens=_INDEXER_MIXED_EXTEND_LENS.copy(),
            seq_lens=_INDEXER_MIXED_SEQ_LENS.copy(),
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Exact PCG/BCG eager split-op contract for the fixed mixed-context "
            "distribution, including logits chunking."
        ),
    ),
    "indexer_dsa_prefill_m4096": Workload(
        "indexer_dsa_prefill_m4096",
        "indexer_dsa_prefill",
        "prefill",
        1,
        (
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged "
            "-> flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla"
        ),
        dict(
            extend_lens=[512] * 8,
            seq_lens=[8192] * 8,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        "Complete indexer plus the selected SM100 TRT-LLM DSA consumer.",
    ),
    "indexer_dsa_prefill_m4096_c256": Workload(
        "indexer_dsa_prefill_m4096_c256",
        "indexer_dsa_prefill",
        "prefill",
        1,
        (
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged "
            "-> flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla"
        ),
        dict(
            extend_lens=[128] * 32,
            seq_lens=[8192] * 32,
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        "Chunked complete indexer plus selected TRT-LLM DSA consumer.",
    ),
    "indexer_dsa_prefill_m4096_mixed": Workload(
        "indexer_dsa_prefill_m4096_mixed",
        "indexer_dsa_prefill",
        "prefill",
        1,
        (
            "Indexer._fused_q_prepare_and_store -> Indexer._get_topk_ragged "
            "-> flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla"
        ),
        dict(
            extend_lens=_INDEXER_MIXED_EXTEND_LENS.copy(),
            seq_lens=_INDEXER_MIXED_SEQ_LENS.copy(),
            hidden=6144,
            q_lora_rank=2048,
            heads=32,
            head_dim=128,
            sparse_topk=2048,
            page_size=64,
            mem_fraction_static=0.92,
            logits_free_mem_fraction=0.2,
            topk_transform="paged",
        ),
        (
            "Fixed mixed-context complete indexer plus the selected TRT-LLM "
            "DSA consumer."
        ),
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
    }
