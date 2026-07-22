"""Exact TRT-LLM DSA prefill call with programmatic dependent launch disabled."""

from __future__ import annotations

def run(inputs, runtime):
    import flashinfer.decode

    p = runtime.workload.params
    out = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=inputs["query"],
        kv_cache=inputs["kv_cache"],
        workspace_buffer=inputs["workspace"],
        qk_nope_head_dim=p["qk_nope_head_dim"],
        kv_lora_rank=p["kv_lora_rank"],
        qk_rope_head_dim=p["qk_rope_head_dim"],
        block_tables=inputs["block_tables"],
        seq_lens=inputs["seq_lens"],
        max_seq_len=inputs["max_seq_len"],
        sparse_mla_top_k=inputs["sparse_topk"],
        bmm1_scale=inputs["bmm1_scale"],
        backend="trtllm-gen",
        enable_pdl=False,
    )
    if out.ndim == 4 and out.shape[1] == 1:
        out = out.squeeze(1)
    return out
