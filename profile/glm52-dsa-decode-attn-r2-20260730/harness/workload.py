"""Self-contained M16/M32 FlashMLA sparse-decode workload for round 2.

The FlashMLA campaign's `serving_native.runner.Runtime` lives on a different
kernel-harness lineage than this round's worktree, whose runner/workloads carry
the MoE-W2 / o_proj / fused-qkv-a work instead.  Vendoring that runner would
clobber unrelated committed work, so this module reproduces exactly the tensor
construction of `Runtime._build_dsa_flashmla_kv` (committed at
`goal/glm52-hotspot-flashmla-sparse-decode`) and nothing else.  The fixture is
asserted against the promotional bucket by every caller: KV `(2049|4097, 64, 1,
656)` FP8 E4M3FN, Q `(M, 1, 64, 576)` BF16, top-k 2048, page size 64, V dim 512,
softmax scale 0.0625, and the exact `num_splits` prefix (8 per request at M16, 4
at M32).
"""

from __future__ import annotations

from typing import Any

BUCKETS = {
    16: {"pages": 2049, "splits_per_request": 8},
    32: {"pages": 4097, "splits_per_request": 4},
}
Q_HEADS = 64
Q_HEAD_DIM = 576
V_HEAD_DIM = 512
KV_CACHE_DIM = 656
PAGE_SIZE = 64
SPARSE_TOPK = 2048
# 8192-token context with a top-2048 sparse selection, exactly as the committed
# `dsa_flashmla_kv_decode_{m}` workload declares.  This is what makes the KV
# fixture 2049 pages at M16 and 4097 at M32: (64 + M*8192)/64.
CONTEXT = 8192
SOFTMAX_SCALE = 0.0625
NUM_SM_PARTS = 148


def build_inputs(m: int, device, torch) -> dict[str, Any]:
    if m not in BUCKETS:
        raise ValueError(f"unsupported bucket M={m}")
    from sgl_kernel.flash_mla import get_mla_metadata
    from sglang.srt.layers.attention.dsa.quant_k_cache import quantize_k_cache

    def gen(seed: int):
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        return g

    q = (
        torch.randn(
            (m, 1, Q_HEADS, Q_HEAD_DIM),
            device=device,
            dtype=torch.bfloat16,
            generator=gen(14),
        )
        * 0.05
    )
    # SGLang reserves physical token slot 0 as the padding/dummy sink.  Keeping
    # the whole first page unused makes every sequence page-aligned and every
    # sparse index a live production-style physical slot.
    reserved_tokens = PAGE_SIZE
    logical_kv = (
        torch.randn(
            (
                (reserved_tokens + m * CONTEXT) // PAGE_SIZE,
                PAGE_SIZE,
                1,
                Q_HEAD_DIM,
            ),
            device=device,
            dtype=torch.bfloat16,
            generator=gen(15),
        )
        * 0.05
    )
    # Production stores [512 FP8 no-PE | 4 FP32 scales | 64 BF16 RoPE] as 656
    # byte-addressed float8 elements per token.  Quantization is setup, not part
    # of the timed decode region, matching the live KV-store path.
    kv_cache = quantize_k_cache(logical_kv)
    del logical_kv

    # The live indexer emits physical token-slot indices; a deterministic affine
    # permutation exercises sparse page gathers instead of a contiguous slice.
    positions = torch.arange(SPARSE_TOPK, dtype=torch.int64, device=device)
    positions = (positions * 4051) % CONTEXT
    sequence_bases = reserved_tokens + (
        torch.arange(m, dtype=torch.int64, device=device) * CONTEXT
    )
    indices = (sequence_bases[:, None] + positions[None, :]).to(torch.int32)
    indices = indices.unsqueeze(1).contiguous()

    # _forward_flashmla_kv passes the DSA-clamped lengths (min(seq, topk)).
    cache_seqlens = torch.full(
        (m,), min(CONTEXT, SPARSE_TOPK), dtype=torch.int32, device=device
    )
    tile_scheduler_metadata, num_splits = get_mla_metadata(
        cache_seqlens=cache_seqlens,
        num_q_tokens_per_head_k=Q_HEADS,
        num_heads_k=1,
        num_heads_q=Q_HEADS,
        is_fp8_kvcache=True,
        topk=SPARSE_TOPK,
    )
    return {
        "q": q,
        "kv_cache": kv_cache,
        "cache_seqlens": cache_seqlens,
        "indices": indices,
        "block_table": torch.empty((m, 0), dtype=torch.int32, device=device),
        "tile_scheduler_metadata": tile_scheduler_metadata,
        "num_splits": num_splits,
        "head_dim_v": V_HEAD_DIM,
        "softmax_scale": SOFTMAX_SCALE,
    }


def assert_promotional_bucket(m: int, inputs: dict[str, Any]) -> list[int]:
    """Fail closed unless the fixture is the exact promotional ABI."""
    bucket = BUCKETS[m]
    if tuple(inputs["kv_cache"].shape) != (bucket["pages"], PAGE_SIZE, 1, KV_CACHE_DIM):
        raise AssertionError(
            f"page fixture does not match the promotional bucket: "
            f"{tuple(inputs['kv_cache'].shape)}"
        )
    if str(inputs["kv_cache"].dtype) != "torch.float8_e4m3fn":
        raise AssertionError(f"kv_cache dtype {inputs['kv_cache'].dtype}")
    if tuple(inputs["q"].shape) != (m, 1, Q_HEADS, Q_HEAD_DIM):
        raise AssertionError(f"q shape {tuple(inputs['q'].shape)}")
    if tuple(inputs["indices"].shape) != (m, 1, SPARSE_TOPK):
        raise AssertionError(f"indices shape {tuple(inputs['indices'].shape)}")
    expected = list(range(0, 129, bucket["splits_per_request"]))
    actual = inputs["num_splits"].detach().cpu().tolist()
    if actual != expected:
        raise AssertionError(f"unexpected num_splits: {actual} != {expected}")
    return actual


def runtime_evidence(m: int, inputs: dict[str, Any]) -> dict[str, Any]:
    split_prefix = inputs["num_splits"].detach().cpu().tolist()
    return {
        "selected_backend": "flashmla_kv",
        "python_symbol": "sgl_kernel.flash_mla.flash_mla_with_kvcache",
        "torch_op": "sgl_kernel::fwd_kvcache_mla",
        "sm100_instantiation": "csrc/sm100/decode/head64/instantiations/v32.cu",
        "main_kernel_pattern": "flash_fwd_splitkv_mla_fp8_sparse_kernel*",
        "combine_kernel_pattern": "flash_fwd_mla_combine_kernel*",
        "m": m,
        "q": {
            "shape": list(inputs["q"].shape),
            "stride": list(inputs["q"].stride()),
            "dtype": str(inputs["q"].dtype),
        },
        "kv_cache": {
            "shape": list(inputs["kv_cache"].shape),
            "stride": list(inputs["kv_cache"].stride()),
            "dtype": str(inputs["kv_cache"].dtype),
            "bytes_per_token": inputs["kv_cache"].shape[-1],
        },
        "indices": {
            "shape": list(inputs["indices"].shape),
            "stride": list(inputs["indices"].stride()),
            "dtype": str(inputs["indices"].dtype),
        },
        "cache_seqlens": inputs["cache_seqlens"].detach().cpu().tolist(),
        "tile_scheduler_metadata_shape": list(
            inputs["tile_scheduler_metadata"].shape
        ),
        "num_splits_prefix": split_prefix,
        "splits_per_request": [
            end - begin for begin, end in zip(split_prefix, split_prefix[1:])
        ],
        "softmax_scale": inputs["softmax_scale"],
        "stream": "torch current CUDA stream",
    }
