# B300 MoE SwiGLU+quant decode A/B (N=50, S=32768)

## Winners (e2e-proven only)
- FlashMLA sparse decode **P1+c2** (not r2a)
- `o_proj` / `index_q_upproj` fixed_nk graph-only (M16|M32)
- MoE gate/up/down via `SGLANG_GLM52_INFINI_MOE_ALIGN=1`

## Optional candidates
- `swiglu`: same winners stack plus the valid-CTA masked activation
- `r2a`: same winners stack with only FlashMLA P1 replaced by r2a;
  requires `FLASHMLA_R2A_SO`
- `p1_before r2a p1_after`: brackets r2a with two independently started
  P1 servers so host/service drift is visible
- `router_before router_ids router_after`: brackets direct masked-int64
  router output with two independently started stock router/DeepEP servers

## Excluded
- `fused_qkv_a_proj` (leaf win, e2e historically flat/noisy)
- `dsa_prefill_attn`, `q_b` / `index_k` / `index_score`

## Protocol
- Per label: one serve (cuda_graph_max_bs=32)
- DeepEP mode: auto; chunked prefill=2048; max prefill tokens=16384; mem fraction=0.83
- Fixed-KV series mode: 1; decode-shaped warmup runs excluded from statistics: 2
- Validate-only mode: 0; when enabled, stop after graph capture and all-rank module selection proof
- When fixed-KV series mode is 0, every run independently flushes stale radix state and rebuilds the same deterministic random-id prefixes
- When fixed-KV series mode is 1, every label/BS cell flushes once, builds the deterministic 32768-64-token prefixes once, and then sends paired requests whose unique 64-token tails prevent measured-suffix cache reuse
- Required measured cache-hit rate: at least 0.99 (target: 0.998); multi-batch mode is disabled so TTFT/ITL remain valid
- Runs per label and global BS: **50**
- Metric: TPOT/ITL = (latency − last_ttft) / output_len × 1000 (ms)
- Report: mean / median / std / p10 / p90 / min / max, winners vs candidate
