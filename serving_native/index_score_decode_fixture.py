"""Locked GLM-5.2 decode index-score fixture (production paged-MQA ABI).

Rebuilds the exact rank-local tensors that
``Indexer._get_topk_paged`` hands to
``deepgemm_paged_mqa_logits_split -> deep_gemm.fp8_paged_mqa_logits`` and then
to ``topk_transform_512_v2`` at decode ``next_n=1``.

The ABI is frozen from the 2026-07-23 indexer-score campaign
(``glm52-goal-runs/16-indexer_score_decode``) so this round's numbers are
comparable with that no-replacement record:

===================  ==========================================
Q                    FP8 E4M3 ``[M, 32, 128]`` (unsqueezed to
                     ``[M, 1, 32, 128]`` by the split wrapper)
index K cache        fused uint8 ``[M*128, 64, 1, 132]``
weights              FP32 ``[M, 32]``
compact page table   int32 ``[M, 128]``
context / page       8192 / 64
schedule metadata    int32 ``[sm_count + 1, 2]``
logits               FP32 ``[M, 8192]``
top-k                2048 physical page slots per row
===================  ==========================================

Nothing here is a candidate: it only produces inputs and runs the *stock*
production callables.  Candidate wiring lives in the contract driver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Frozen decode geometry.  Any deviation is a contract error, not a knob.
INDEX_HEADS = 32
INDEX_HEAD_DIM = 128
CONTEXT = 8192
PAGE_SIZE = 64
INDEX_TOPK = 2048
NEXT_N = 1
CLEAN_LOGITS = False
PAGES_PER_SEQUENCE = CONTEXT // PAGE_SIZE  # 128
HEAD_DIM_WITH_SF = INDEX_HEAD_DIM + 4  # 132
M_VALUES = (16, 32)


def frozen_abi() -> dict[str, Any]:
    """Machine-readable statement of the locked interface."""
    return {
        "entry": (
            "sglang.srt.layers.attention.dsa.dsa_indexer.Indexer._get_topk_paged"
        ),
        "score_call": (
            "sglang.jit_kernel.dsa.paged_mqa_logits."
            "deepgemm_paged_mqa_logits_split -> deep_gemm.fp8_paged_mqa_logits"
        ),
        "topk_call": "sglang.jit_kernel.dsv4.topk.topk_transform_512_v2",
        "index_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "context": CONTEXT,
        "page_size": PAGE_SIZE,
        "index_topk": INDEX_TOPK,
        "next_n": NEXT_N,
        "clean_logits": CLEAN_LOGITS,
        "head_dim_with_sf": HEAD_DIM_WITH_SF,
        "q_dtype": "float8_e4m3fn",
        "weights_dtype": "float32",
        "logits_dtype": "float32",
        "m_values": list(M_VALUES),
    }


@dataclass
class ScoreInputs:
    """Everything the frozen score + top-k region reads."""

    m: int
    context: int
    sm_count: int
    q_fp8: Any
    kv_cache_fused: Any
    weights: Any
    ctx_lens_2d: Any
    ctx_lens_1d: Any
    block_tables: Any
    schedule_metadata: Any
    topk_metadata: Any
    out_page_indices: Any

    def contract(self, torch) -> dict[str, Any]:
        def t(name: str, value: Any) -> dict[str, Any]:
            return {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "stride": list(value.stride()),
                "contiguous": bool(value.is_contiguous()),
            }

        return {
            "m": self.m,
            "context": self.context,
            "sm_count": self.sm_count,
            "tensors": [
                t("q_fp8", self.q_fp8),
                t("kv_cache_fused", self.kv_cache_fused),
                t("weights", self.weights),
                t("ctx_lens_2d", self.ctx_lens_2d),
                t("block_tables", self.block_tables),
                t("schedule_metadata", self.schedule_metadata),
                t("out_page_indices", self.out_page_indices),
            ],
        }


def _fused_kv_cache(torch, device, generator, num_pages: int):
    """Build the fused uint8 index-K cache with the exact DeepGEMM layout.

    Per physical page: ``64 x 128`` FP8 values, then ``64`` FP32 scales.
    ``fp8_mqa_logits_make_fused_kv`` loops in Python over every page, which is
    far too slow for ``M * 128`` pages, so this builds the same bytes with two
    vectorised copies.  The layout is asserted against the SGLang helper on a
    small slice by the caller's self-check.
    """
    kv_seed = torch.randn(
        (num_pages, PAGE_SIZE, INDEX_HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    kv_scale = torch.full(
        (num_pages, PAGE_SIZE), 2.0**-6, device=device, dtype=torch.float32
    )
    kv_fp8 = (kv_seed / kv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)

    block_bytes = PAGE_SIZE * HEAD_DIM_WITH_SF
    scale_offset = PAGE_SIZE * INDEX_HEAD_DIM
    fused = torch.empty(num_pages, block_bytes, dtype=torch.uint8, device=device)
    fused[:, :scale_offset] = kv_fp8.view(torch.uint8).reshape(num_pages, -1)
    fused[:, scale_offset:] = kv_scale.contiguous().view(torch.uint8).reshape(
        num_pages, -1
    )
    return fused.view(num_pages, PAGE_SIZE, 1, HEAD_DIM_WITH_SF), kv_fp8, kv_scale


def build_inputs(
    torch,
    device,
    m: int,
    *,
    sm_count: int,
    seed: int = 30,
    context: int | None = None,
    allow_unlocked: bool = False,
) -> ScoreInputs:
    """Construct one locked decode bucket.

    ``context`` and ``allow_unlocked`` exist only for diagnostic sweeps; the
    decision-bearing lanes always use the frozen ``M_VALUES`` at ``CONTEXT``.
    """
    import deep_gemm
    from sglang.jit_kernel.dsv4.topk import plan_topk_v2

    if m not in M_VALUES and not allow_unlocked:
        raise ValueError(f"unlocked decode bucket: {m}")
    context = CONTEXT if context is None else context
    if context % PAGE_SIZE:
        raise ValueError("context must be a whole number of page-64 pages")
    pages_per_sequence = context // PAGE_SIZE

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    num_pages = m * pages_per_sequence
    kv_cache_fused, _, _ = _fused_kv_cache(torch, device, generator, num_pages)

    q_seed = torch.randn(
        (m, INDEX_HEADS, INDEX_HEAD_DIM),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    # Production quantises Q with a per-token-group scale then folds the scale
    # into `weights`; the score kernel itself only ever sees FP8 Q and FP32
    # weights, so the fixture reproduces exactly that pair.
    q_fp8 = (q_seed * 8.0).to(torch.float8_e4m3fn)
    weights = (
        torch.randn(
            (m, INDEX_HEADS),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ).abs()
        * (INDEX_HEAD_DIM**-0.5)
    ).contiguous()

    block_tables = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .view(m, pages_per_sequence)
        .contiguous()
    )
    ctx_lens_1d = torch.full((m,), context, device=device, dtype=torch.int32)
    ctx_lens_2d = ctx_lens_1d.unsqueeze(-1).contiguous()

    schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
        ctx_lens_2d, PAGE_SIZE, sm_count
    )
    topk_metadata = plan_topk_v2(ctx_lens_1d)
    out_page_indices = torch.empty(
        (m, min(INDEX_TOPK, context)), device=device, dtype=torch.int32
    )

    return ScoreInputs(
        m=m,
        context=context,
        sm_count=sm_count,
        q_fp8=q_fp8,
        kv_cache_fused=kv_cache_fused,
        weights=weights,
        ctx_lens_2d=ctx_lens_2d,
        ctx_lens_1d=ctx_lens_1d,
        block_tables=block_tables,
        schedule_metadata=schedule_metadata,
        topk_metadata=topk_metadata,
        out_page_indices=out_page_indices,
    )


def stock_score(inp: ScoreInputs):
    """The exact production score call (stock DeepGEMM, split wrapper)."""
    import deep_gemm
    from sglang.jit_kernel.dsa.paged_mqa_logits import (
        deepgemm_paged_mqa_logits_split,
    )

    return deepgemm_paged_mqa_logits_split(
        deep_gemm.fp8_paged_mqa_logits,
        inp.q_fp8,
        inp.kv_cache_fused,
        inp.weights,
        inp.ctx_lens_2d,
        inp.block_tables,
        inp.schedule_metadata,
        inp.context,
        q_offset=inp.m,
    )


def topk(inp: ScoreInputs, logits) -> None:
    """The exact production fused top-k + page-table transform."""
    from sglang.jit_kernel.dsv4.topk import topk_transform_512_v2

    topk_transform_512_v2(
        logits,
        inp.ctx_lens_1d,
        inp.block_tables,
        inp.out_page_indices,
        PAGE_SIZE,
        inp.topk_metadata,
    )


def stock_region(inp: ScoreInputs) -> None:
    """Score + top-k: the smallest production span containing the leaf.

    ``_mask_init_and_local_tokens`` is a no-op at the configured zero init/local
    masks (verified in the 2026-07-23 campaign), so the region is exactly the
    two device launches the indexer performs between Q preparation and DSA.
    """
    logits = stock_score(inp)
    topk(inp, logits)
