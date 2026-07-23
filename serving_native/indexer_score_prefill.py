"""Production-method fixture for GLM-5.2 prefill indexer score and top-k.

The timed reference calls ``Indexer._get_topk_ragged`` itself.  This module
only supplies the state that the model runner normally owns: flattened FP8
index-K cache data, DSA metadata, forward context, and an uninitialized
``Indexer`` shell carrying the real method's runtime attributes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional


@dataclass
class IndexerScoreFixture:
    indexer: Any
    metadata: Any
    forward_batch: Any
    forward_context: Any
    q_fp8: Any
    weights: Any
    k_fp8: Any
    k_scale: Any
    device_index: int
    production_budget_bytes: int
    total_memory_bytes: int
    free_memory_bytes_at_build: int
    q_offset: int
    k_offset: int
    stock_max_rows: int
    stock_chunk_rows: list[int]
    batch_size: int
    extend_lens: list[int]
    seq_lens: list[int]


class _ProductionIndexKVPool:
    """Page-64 index-K pool using SGLang's production gather accessor."""

    def __init__(self, page_size: int, fused_cache):
        self.page_size = page_size
        self.index_head_dim = 128
        self.quant_block_size = 128
        self.device = fused_cache.device
        self._fused_cache = fused_cache
        self.get_k_and_s_override = None

    def invalidate_index_buffer_for_layer(self, layer_id: int) -> None:
        del layer_id

    def _is_layer_owned(self, layer_id: int) -> bool:
        del layer_id
        return True

    def get_index_k_with_scale_buffer(self, layer_id: int):
        del layer_id
        return self._fused_cache

    def get_index_k_scale_buffer(
        self,
        layer_id,
        indexer_seq_len,
        block_tables,
        seq_len_sum,
        max_seq_len,
    ):
        if self.get_k_and_s_override is not None:
            return self.get_k_and_s_override(
                self,
                self._fused_cache,
                page_indices=block_tables,
                seq_len_tensor=indexer_seq_len,
                seq_len_sum=seq_len_sum,
                max_seq_len=max_seq_len,
            )

        from sglang.srt.layers.attention.dsa.index_buf_accessor import GetKAndS

        del layer_id
        return GetKAndS.execute(
            self,
            self._fused_cache,
            page_indices=block_tables,
            seq_len_tensor=indexer_seq_len,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )


class _FixtureAttentionBackend:
    """Minimum production-facing backend surface used by indexer methods."""

    def __init__(self, pool, metadata):
        self.token_to_kv_pool = pool
        self.req_to_token_pool = None
        self._metadata = metadata

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        del layer_id, forward_batch
        return self._metadata


def _prefix_sums(values: list[int]) -> list[int]:
    result = [0]
    for value in values:
        result.append(result[-1] + value)
    return result


def _chunk_rows(q_offset: int, max_rows: int) -> list[int]:
    return [
        min(max_rows, q_offset - start)
        for start in range(0, q_offset, max_rows)
    ]


def build_inputs(runtime) -> dict[str, Any]:
    """Build deterministic tensors with the production FP8 score ABI."""
    import deep_gemm
    import torch

    from sglang.jit_kernel.dsv4 import fused_q_indexer_rope_first_quant
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
        DSATopKBackend,
        TopkTransformMethod,
    )
    from sglang.srt.layers.attention.dsa_backend import DSAIndexerMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext

    p = runtime.workload.params
    extend_lens = [int(value) for value in p["extend_lens"]]
    seq_lens = [int(value) for value in p["seq_lens"]]
    if len(extend_lens) != len(seq_lens) or not extend_lens:
        raise ValueError("extend_lens and seq_lens must have the same nonzero length")
    if any(q <= 0 or q > k for q, k in zip(extend_lens, seq_lens)):
        raise ValueError("each request requires 0 < extend_len <= seq_len")
    if any(k % p["page_size"] for k in seq_lens):
        raise ValueError("this exact fixture requires page-aligned sequence lengths")

    q_offset = sum(extend_lens)
    k_offset = sum(seq_lens)
    if q_offset != 4096:
        raise ValueError(f"prefill score workload fixes local M=4096, got {q_offset}")

    device = runtime.device
    generator = runtime._generator(41)
    heads = int(p["heads"])
    head_dim = int(p["head_dim"])

    # This is the exact producer ABI used by the reached fusion path:
    # RoPE-first per-head FP8 Q plus the per-head quantization scale folded
    # into the FP32 gate weight.
    q_bf16 = torch.randn(
        (q_offset, heads, head_dim),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    raw_weights = torch.randn(
        (q_offset, heads),
        device=device,
        dtype=torch.bfloat16,
        generator=runtime._generator(42),
    )
    max_seq_len = max(seq_lens)
    half_rope = 32
    cos = torch.randn(
        (max_seq_len, half_rope),
        device=device,
        dtype=torch.float32,
        generator=runtime._generator(43),
    )
    sin = torch.randn(
        (max_seq_len, half_rope),
        device=device,
        dtype=torch.float32,
        generator=runtime._generator(44),
    )
    cos_sin_cache = torch.cat((cos, sin), dim=-1)
    positions_cpu = [
        position
        for seq_len, extend_len in zip(seq_lens, extend_lens)
        for position in range(seq_len - extend_len, seq_len)
    ]
    positions = torch.tensor(positions_cpu, device=device, dtype=torch.int32)
    q_fp8, weights = fused_q_indexer_rope_first_quant(
        q_bf16,
        raw_weights,
        head_dim**-0.5 * heads**-0.5,
        cos_sin_cache,
        positions,
    )

    # The production cache accessor returns flattened E4M3 values and one
    # FP32 scale per 128-D token.
    k_bf16 = torch.randn(
        (k_offset, head_dim),
        device=device,
        dtype=torch.bfloat16,
        generator=runtime._generator(45),
    )
    k_fp8, k_scale = deep_gemm.utils.math.per_token_cast_to_fp8(
        k_bf16, use_ue8m0=False
    )
    if k_scale.ndim == 1:
        k_scale = k_scale.unsqueeze(-1)
    if k_scale.dtype != torch.float32:
        k_scale = k_scale.float()
    page_size = int(p["page_size"])
    num_pages = k_offset // page_size
    k_pages = (
        k_fp8.view(num_pages, page_size, head_dim)
        .view(torch.uint8)
        .reshape(num_pages, page_size * head_dim)
    )
    scale_pages = (
        k_scale.view(num_pages, page_size)
        .contiguous()
        .view(torch.uint8)
        .reshape(num_pages, page_size * 4)
    )
    fused_k_cache = torch.cat((k_pages, scale_pages), dim=1)

    del q_bf16, raw_weights, cos, sin, cos_sin_cache, positions, k_bf16

    q_prefix = _prefix_sums(extend_lens)
    k_prefix = _prefix_sums(seq_lens)
    ks_cpu: list[int] = []
    ke_cpu: list[int] = []
    expanded_cpu: list[int] = []
    token_to_batch_cpu: list[int] = []
    for batch_idx, (extend_len, seq_len, k_start) in enumerate(
        zip(extend_lens, seq_lens, k_prefix)
    ):
        expanded = list(range(seq_len - extend_len + 1, seq_len + 1))
        ks_cpu.extend([k_start] * extend_len)
        expanded_cpu.extend(expanded)
        ke_cpu.extend(k_start + value for value in expanded)
        token_to_batch_cpu.extend([batch_idx] * extend_len)

    ks = torch.tensor(ks_cpu, device=device, dtype=torch.int32)
    ke = torch.tensor(ke_cpu, device=device, dtype=torch.int32)
    seq_lens_expanded = torch.tensor(
        expanded_cpu, device=device, dtype=torch.int32
    )
    token_to_batch_idx = torch.tensor(
        token_to_batch_cpu, device=device, dtype=torch.int32
    )
    seq_lens_gpu = torch.tensor(seq_lens, device=device, dtype=torch.int32)
    seq_lens_cpu = torch.tensor(seq_lens, device="cpu", dtype=torch.int64)
    cu_seqlens_q = torch.tensor(q_prefix, device=device, dtype=torch.int32)
    cu_seqlens_k = torch.tensor(k_prefix, device=device, dtype=torch.int32)

    max_pages = max_seq_len // page_size
    real_page_table = torch.full(
        (len(seq_lens), max_pages), -1, device=device, dtype=torch.int32
    )
    page_table_1 = torch.full(
        (len(seq_lens), max_seq_len), -1, device=device, dtype=torch.int32
    )
    for batch_idx, (seq_len, k_start) in enumerate(zip(seq_lens, k_prefix)):
        page_table_1[batch_idx, :seq_len] = torch.arange(
            k_start, k_start + seq_len, device=device, dtype=torch.int32
        )
        page_start = k_start // page_size
        page_count = seq_len // page_size
        real_page_table[batch_idx, :page_count] = torch.arange(
            page_start,
            page_start + page_count,
            device=device,
            dtype=torch.int32,
        )

    attn_metadata = SimpleNamespace(
        cache_seqlens_int32=seq_lens_gpu,
        real_page_table=real_page_table,
        page_table_1=page_table_1,
        dsa_seqlens_expanded=seq_lens_expanded,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        topk_indices_offset=None,
        indexer_k_start_end=(ks, ke),
        indexer_seq_lens_cpu=seq_lens_cpu,
        indexer_seq_lens=seq_lens_gpu,
        token_to_batch_idx=token_to_batch_idx,
    )
    transform = (
        TopkTransformMethod.PAGED
        if p["topk_transform"] == "paged"
        else TopkTransformMethod.RAGGED
    )
    metadata = DSAIndexerMetadata(
        attn_metadata=attn_metadata,
        topk_transform_method=transform,
        topk_backend=DSATopKBackend.SGL_KERNEL,
        force_unfused_topk=False,
    )

    pool = _ProductionIndexKVPool(page_size, fused_k_cache)
    backend = _FixtureAttentionBackend(pool, metadata)
    forward_context = ForwardContext(attn_backend=backend)
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens=seq_lens_gpu,
        seq_lens_cpu=seq_lens_cpu,
        extend_seq_lens_cpu=extend_lens,
        extend_num_tokens=q_offset,
    )

    # Avoid constructing model weights while retaining the production method,
    # constants, and SM-reservation context manager.
    indexer = object.__new__(Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_topk = int(p["sparse_topk"])
    indexer.num_init_tokens = 0
    indexer.num_local_tokens = 0
    indexer.sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    indexer.logits_with_pp_recv = False

    props = torch.cuda.get_device_properties(device)
    free_memory, _ = torch.cuda.mem_get_info(device)
    total_budget = int(
        props.total_memory * Indexer._MQA_LOGITS_TOTAL_MEM_FRACTION
    )
    static_free = int(
        props.total_memory * max(0.0, 1.0 - float(p["mem_fraction_static"]))
    )
    static_budget = min(
        int(static_free * float(p["logits_free_mem_fraction"])),
        total_budget,
    )
    production_budget = max(
        1,
        min(
            int(free_memory * float(p["logits_free_mem_fraction"])),
            static_budget,
        ),
    )
    indexer._mqa_logits_budget_bytes = {runtime.device.index: production_budget}

    bytes_per_row = k_offset * Indexer._MQA_LOGITS_BYTES_PER_ELEM
    logits_bytes = q_offset * bytes_per_row
    if (
        q_offset * k_offset < Indexer._MQA_LOGITS_STATIC_SKIP_ELEMS
        or logits_bytes <= production_budget
    ):
        stock_max_rows = q_offset
        stock_rows = [q_offset]
    else:
        stock_max_rows = min(
            q_offset, max(1, production_budget // max(bytes_per_row, 1))
        )
        stock_rows = _chunk_rows(q_offset, stock_max_rows)

    fixture = IndexerScoreFixture(
        indexer=indexer,
        metadata=metadata,
        forward_batch=forward_batch,
        forward_context=forward_context,
        q_fp8=q_fp8,
        weights=weights,
        k_fp8=k_fp8,
        k_scale=k_scale,
        device_index=runtime.device.index,
        production_budget_bytes=production_budget,
        total_memory_bytes=props.total_memory,
        free_memory_bytes_at_build=free_memory,
        q_offset=q_offset,
        k_offset=k_offset,
        stock_max_rows=stock_max_rows,
        stock_chunk_rows=stock_rows,
        batch_size=len(seq_lens),
        extend_lens=extend_lens,
        seq_lens=seq_lens,
    )
    return {"fixture": fixture}


def balanced_budget_bytes(fixture: IndexerScoreFixture) -> Optional[int]:
    """Return a smaller safe budget that evenly divides the minimum chunk count."""
    if len(fixture.stock_chunk_rows) <= 1:
        return None
    num_chunks = len(fixture.stock_chunk_rows)
    balanced_rows = math.ceil(fixture.q_offset / num_chunks)
    if balanced_rows >= fixture.stock_max_rows:
        return None
    return balanced_rows * fixture.k_offset * 4


def run(
    inputs: dict[str, Any],
    *,
    budget_override_bytes: Optional[int] = None,
):
    """Invoke the exact production score/top-k method."""
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.model_executor.forward_context import forward_context

    fixture: IndexerScoreFixture = inputs["fixture"]
    indexer = fixture.indexer
    original_budget = indexer._mqa_logits_budget_bytes[fixture.device_index]
    if budget_override_bytes is not None:
        if budget_override_bytes <= 0 or budget_override_bytes > original_budget:
            raise ValueError("candidate budget must be positive and no larger than stock")
        indexer._mqa_logits_budget_bytes[fixture.device_index] = int(
            budget_override_bytes
        )
    try:
        with forward_context(fixture.forward_context):
            return Indexer._get_topk_ragged(
                indexer,
                enable_dual_stream=False,
                forward_batch=fixture.forward_batch,
                layer_id=0,
                q_fp8=fixture.q_fp8,
                weights=fixture.weights,
                metadata=fixture.metadata,
            )
    finally:
        indexer._mqa_logits_budget_bytes[fixture.device_index] = original_budget


def describe(inputs: dict[str, Any]) -> dict[str, Any]:
    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    fixture: IndexerScoreFixture = inputs["fixture"]
    balanced_budget = balanced_budget_bytes(fixture)
    balanced_rows = None
    if balanced_budget is not None:
        balanced_rows = balanced_budget // (fixture.k_offset * 4)
    short_forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=torch.tensor(
            [fixture.indexer.index_topk], device="cpu", dtype=torch.int64
        ),
    )
    return {
        "production_symbol_invoked": (
            "sglang.srt.layers.attention.dsa.dsa_indexer."
            "Indexer._get_topk_ragged"
        ),
        "q_count": fixture.q_offset,
        "batch_size_local": fixture.batch_size,
        "extend_lens": fixture.extend_lens,
        "seq_lens": fixture.seq_lens,
        "expanded_seq_len_min": min(
            seq_len - extend_len + 1
            for seq_len, extend_len in zip(
                fixture.seq_lens, fixture.extend_lens
            )
        ),
        "expanded_seq_len_max": max(fixture.seq_lens),
        "k_range": [0, fixture.k_offset],
        "k_count": fixture.k_offset,
        "logits_bytes": fixture.q_offset * fixture.k_offset * 4,
        "production_logits_budget_bytes": fixture.production_budget_bytes,
        "logits_budget_contract": (
            "min(free_cuda_bytes * 0.2, "
            "total_cuda_bytes * (1 - mem_fraction_static) * 0.2, "
            "total_cuda_bytes * 0.3)"
        ),
        "chunked": len(fixture.stock_chunk_rows) > 1,
        "stock_chunk_rows": fixture.stock_chunk_rows,
        "balanced_candidate_max_rows": balanced_rows,
        "current_forward_skips_logits": (
            fixture.indexer._should_skip_logits_computation(
                fixture.forward_batch
            )
        ),
        "short_extend_without_speculative_skips_logits": (
            fixture.indexer._should_skip_logits_computation(
                short_forward_batch
            )
        ),
        "graph_split_short_extend_skips_inside_split": (
            fixture.indexer._should_skip_logits_computation(
                short_forward_batch
            )
        ),
        "clean_logits": False,
        "mqa_backend": "deep_gemm.fp8_mqa_logits",
        "topk_backend": "sgl-kernel",
        "topk_transform": "paged",
        "topk": fixture.indexer.index_topk,
        "sm_count": fixture.indexer.sm_count,
        "pipeline_parallel_size": 1,
        "pipeline_recv_reserved_sms": 0,
        "total_memory_bytes": fixture.total_memory_bytes,
        "free_memory_bytes_at_build": fixture.free_memory_bytes_at_build,
    }
