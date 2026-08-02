# Decode TPOT summary (S=32768, out_len=48, N≈50)

Measured labels, in server-start order: router_before -> router_ids -> router_after.

| label | global_BS | n | mean ITL (ms) | median ITL (ms) | stdev | p10 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| router_before | 128 | 50 | 31.384 | 31.383 | 0.087 | 31.255 | 31.489 | 31.181 | 31.571 |
| router_ids | 128 | 50 | 31.410 | 31.418 | 0.117 | 31.248 | 31.546 | 31.089 | 31.589 |
| router_after | 128 | 50 | 31.384 | 31.389 | 0.095 | 31.259 | 31.503 | 31.177 | 31.588 |

## Comparisons against first label (router_before)

- **BS=128, router_before vs router_ids**: 31.383 → 31.418 ms (**0.9989×**, -0.035 ms, -0.11%); mean 31.384 → 31.410 ms
- **BS=128, router_before vs router_after**: 31.383 → 31.389 ms (**0.9998×**, -0.006 ms, -0.02%); mean 31.384 → 31.384 ms

## Fixed-KV request pairing

- BS=128: all 50 measured prompt sets match exactly across router_before -> router_ids -> router_after by protocol hash.
