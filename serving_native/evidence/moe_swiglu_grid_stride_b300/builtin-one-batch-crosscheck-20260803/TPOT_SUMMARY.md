# Decode TPOT summary (S=32768, out_len=48, N≈1)

Measured labels, in server-start order: winners -> swiglu.

| label | global_BS | n | mean ITL (ms) | median ITL (ms) | stdev | p10 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| winners | 128 | 1 | 31.765 | 31.765 | 0.000 | 31.765 | 31.765 | 31.765 | 31.765 |
| swiglu | 128 | 1 | 29.233 | 29.233 | 0.000 | 29.233 | 29.233 | 29.233 | 29.233 |

## Comparisons against first label (winners)

- **BS=128, winners vs swiglu**: 31.765 → 29.233 ms (**1.0866×**, +2.531 ms, +7.97%); mean 31.765 → 29.233 ms
