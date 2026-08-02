# Decode TPOT summary (S=32768, out_len=240, N≈5)

Both labels use the same winner stack; shared_nq_fused changes only the post-MoE scaled shared+routed add, input RMSNorm, and packed FP8 quant boundary.

| label | global_BS | n | mean ITL (ms) | median ITL (ms) | stdev | p10 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared_nq_stock | 128 | 5 | 27.706 | 27.694 | 0.056 | 27.654 | 27.766 | 27.647 | 27.780 |
| shared_nq_fused | 128 | 5 | 27.754 | 27.667 | 0.218 | 27.639 | 27.956 | 27.631 | 28.142 |

## shared_nq_stock vs shared_nq_fused (median ITL)

- **BS=128**: stock median 27.694 → fused 27.667 ms (**1.0010×**, +0.027 ms, +0.10%); mean 27.706 → 27.754 ms
