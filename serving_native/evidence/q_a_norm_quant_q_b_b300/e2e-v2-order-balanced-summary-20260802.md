# q_a v2 order-balanced fixed-KV decode result

Real GLM-5.2 FP8 weights, 8xB300 TP8/DP8/EP8, KV=32768/request,
global BS=128 (local M=16), output=240 and measured cache hit=0.998. No profiler
was attached. The order was stock-before (5), candidate-v2 (5), stock-after (5).

| arm | n | mean ITL (ms) | median (ms) | stdev (ms) | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| stock before | 5 | 27.6813 | 27.6921 | 0.0245 | 27.6544 | 27.7011 |
| candidate v2 | 5 | 27.6121 | 27.6208 | 0.0654 | 27.5445 | 27.6659 |
| stock after | 5 | 27.6382 | 27.6492 | 0.0470 | 27.5922 | 27.6707 |
| pooled stock | 10 | 27.6598 | 27.6679 | 0.0420 | 27.6350 | 27.6967 |

- Versus stock-before median: **1.00258x**, 71.25 us/token saved.
- Versus stock-after median: **1.00103x**, 28.33 us/token saved.
- Versus pooled-stock median: **1.00170x**, 47.08 us/token saved.
- Conservative mean comparison (stock-after): **1.00094x**, 26.08 us/token saved.

The result is positive under both run orders, but small. The provider remains
opt-in/default-off until it is replicated in a broader deployment lane or moved
out of runtime JIT compilation.
