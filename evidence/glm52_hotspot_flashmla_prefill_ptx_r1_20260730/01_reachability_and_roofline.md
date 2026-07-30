# flashmla_prefill_ptx_r1 — reachability, ABI lock, and the roofline screen

## 1. Reachability: prefill `flashmla_kv` reaches the *decode* kernel

SGLang resolves DSA prefill and decode backends independently, and the default
GLM-5.2 launch pins `--dsa-prefill-backend flashmla_kv`
(`glm52_opt/default_path_ops_and_shares.md`). `set_dsa_prefill_impl` only
overrides `dsa_prefill_impl` when the backend is the `flashmla_auto` sentinel,
so with an explicit `flashmla_kv` the prefill path always takes the
`dsa_impl == "flashmla_kv"` branch of `forward_extend`
(`python/sglang/srt/layers/attention/dsa_backend.py:2009`), which calls the same
`_forward_flashmla_kv` method decode uses (`:2357`).

That method calls the public
`sgl_kernel.flash_mla.flash_mla_with_kvcache(..., is_fp8_kvcache=True,
indices=...)`, i.e. **the same entry as decode**, with

* batch = local extend tokens, `seq_len_q = 1`,
* `_compute_flashmla_metadata(cache_seqlens=dsa_cache_seqlens_int32, seq_len_q=1)`,
* `dsa_cache_seqlens_int32 = min(seq_len, topk)` = 2048 for every prefill token.

**Measured proof** (`kernel_identity_m4096.json`, torch profiler kernel names,
M=4096): the stock prefill call launches

```
sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel   1725.33 us
smxx::decode::flash_fwd_mla_combine_kernel<bfloat16_t,512,8,160,256>  34.69 us
```

The same two kernel names appear in the production S=64k incremental-prefill
nsys capture (`glm52_opt/nsys_prefill_64k_SUMMARY.md`: 2.6% and 0.1% of GPU
kernel time).

Consequence: the prefill leaf is the **same device template** the accepted
decode P1 edits (`csrc/sm100/decode/head64/kernel.cuh`). Only the decode host
guard (`api.cpp`, `m == 16 ? 2049 : (m == 32 ? 4097 : -1)`) blocks it. The
`csrc/sm100/prefill/sparse/` subtree belongs to the *other* API,
`flash_mla_sparse_fwd`, and is **not** on this path.

Corollary that shaped the plan: the combine is **2.0%** of the prefill chain
(34.7 µs against 1725 µs) versus ~40% at decode M16, so the accepted decode
`combine_c2` has no prefill leverage and was not ported. Confirmed independently
by the r4 chain arithmetic ("a combine that is ~8 µs against a 16–23 µs main
cannot move the chain ≥3%") — at prefill the ratio is 50× worse still.

## 2. Frozen prefill ABI

| Field | Value |
|---|---|
| phase | EXTEND only |
| Q | BF16 contiguous `[M, 1, 64, 576]` |
| KV cache | FP8 E4M3FN contiguous `[pages, 64, 1, 656]`, pool size is a deployment property |
| page size | 64 |
| indices | int32 `[M, 1, 2048]` |
| top-k | 2048 |
| `head_dim_v` | 512 |
| `softmax_scale` | **0.0625** |
| `cache_seqlens` | int32 `[M]`, all 2048 |
| `tile_scheduler_metadata` | int32 `[148, 8]` |
| `num_splits` | int32 `[M+1]` |
| `block_table` | int32 `[M, 0]` (empty; sparse) |
| out / lse | BF16 `[M,1,64,512]` / FP32 `[M,64,1]` |
| locked M | 1024, 2048, 4096 (local extend tokens per DP rank) |

Per-token KV layout is byte-identical to the decode contract: `[0,512)` FP8
NoPE, `[512,528)` 4×FP32 scales, `[528,656)` 64×BF16 RoPE.

The one deliberate difference from the decode gate is that the **pool page count
is not pinned**: in prefill the pool is the whole allocated cache. Everything
the device template indexes with a compile-time 656 B stride is still checked
exactly, and decode-shaped calls are rejected — proven by
`leaf_all_buckets.json` lane `fail_closed` (`decode_m16: rejected: RuntimeError`)
and by the CPU contract `test_decode_gate_rejects_prefill_shapes`.

### Harness fidelity check

The same synthetic builder reproduces the **decode** production spans recorded
in the FlashMLA follow-up plan §0.3 almost exactly, which is what licenses its
prefill numbers:

| | plan §0.3 main / combine | measured here |
|---|---|---|
| M16 | ~17.5 / ~12.5 µs | 17.83 / 12.31 µs |
| M32 | ~25.1 / ~9.8 µs | 24.79 / 8.79 µs |

Index tables are production-shaped (trailing causal window + strided long-range
sweep), not uniform-random, because an incremental-prefill indexer's top-k
overlaps heavily between adjacent query tokens; a `random` mode is retained as a
locality-destroying control.

## 3. Roofline screen — run BEFORE spending any identity

`roofline_screen_causal_local.json`, one lease, machine-measured denominator
(a large BF16 `torch.matmul` in the same process on the same GPU):

* **dense BF16 tensor peak, measured: 1620.9 TFLOP/s**

| phase | M | graph p50 | achieved BF16 | % of measured peak |
|---|---:|---:|---:|---:|
| prefill | 1024 | 433.2 µs | 674.1 TF/s | 41.6% |
| prefill | 2048 | 871.5 µs | 670.2 TF/s | 41.3% |
| prefill | 4096 | 1754.9 µs | 665.7 TF/s | 41.1% |
| decode | 16 | 31.6 µs | 144.4 TF/s | 8.9% |
| decode | 32 | 35.8 µs | 255.1 TF/s | 15.7% |

The kernel dequantizes FP8 KV to BF16 and issues **BF16** `tcgen05` UMMA for
both `QK^T` and `P@V`, so the BF16 roof is the right ceiling. At 41% of it,
throughput headroom exists and is flat across all three prefill M — the kernel
is already in steady state at M=1024, with no short-grid tail.

This screen is what distinguished this goal from
`fp8_o_proj_prefill_ptx_r1`, where the same screen correctly predicted a decode
win would not extend. Here it said "go".
