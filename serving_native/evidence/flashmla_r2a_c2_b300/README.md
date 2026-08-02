# FlashMLA r2a+c2: causal graph win, inconclusive fixed-KV serving

This directory records the GLM-5.2 sparse-decode pipeline-fill experiment on
8xB300. The candidate is correct and shortens the exact production GPU boundary,
but its unprofiled 32K-KV serving effect is smaller than observed baseline drift.
It therefore remains opt-in/default-off.

## Mechanism and production trace

r2a remaps the first logical KV stage away from the shared-memory slot aliased by
Q staging, overlaps that first KV transfer with Q TMA+UTCCP, and removes/narrows
only waits whose destination lifetimes are proven disjoint. It does not change
math, allocation size, ring depth or graph-node count.

In the exact KV=32768, global-BS=128, local-M=16, DP8/TP8/EP8 CUDA Graph:

- sparse main p50: 18.304 -> 17.248 us;
- complete main+combine boundary p50: 21.664 -> 20.609 us;
- following V BMM start: 21.217 -> 20.192 us;
- through V BMM: 26.848 -> 25.792 us;
- aligned rank-median full-graph p50: 30,485.512 -> 30,430.407 us
  (+0.1808%);
- aligned rank-max full-graph p50: 30,841.641 -> 30,670.797 us
  (+0.5539%).

The trace contains 47 complete 3,041-node replays on every rank and 78 exact
FlashMLA stacks per replay. `nsys-flashmla-stack-paired-exact-20260802.json` is
the causal report; the full `.nsys-rep`/SQLite files remain at the source paths
recorded there.

## Correctness and clean provenance

The measured d1a4 shared object has SHA256
`263fc4f2f44cd608343d2908b4fc2a3b90857e8f2cb4cc6df6f7d74d9063f781`.
It passed M16/3073-page and M32/5121-page dynamic-KV matrices with bitwise exact
BF16 output and FP32 LSE for affine, reverse, duplicate and duplicate-plus-`-1`
indices.

The reviewable replacement is clean FlashMLA commit
`f7fbb4effebbe15508517de9832b234f05f3cfa2` on
`goal/glm52-r2a-serving-abi`, shared-object SHA256
`7f72ef723eec56669b700c03ab408a33c896c440d93604ba8625edda64ea082c`.
Its four device sources, normalized SASS and per-function resources are identical
to the measured binary. The clean host ABI also passes the same M16/M32 matrix on
B200 and B300 when every non-empty launch tensor is an aligned nonzero-offset
view. On B300 it then loaded on 8/8 ranks and completed all CUDA Graph buckets;
M16 and M32 each recorded 234 provider hits and unsupported buckets failed closed
to stock.

## Unprofiled fixed-KV A-B-A

Each independently started arm built 32,704 cached tokens once, excluded two
decode-shaped warmups, and measured 50 deterministic requests with unique
64-token tails and output length 48. All 150 rows report cache hit exactly
0.998046875, and all ordered prompt-set IDs match across P1-before, r2a and
P1-after.

| arm | mean ITL | median ITL | stdev |
|---|---:|---:|---:|
| P1 before | 31.370888 ms | 31.367383 ms | 0.110927 ms |
| r2a | 31.366085 ms | 31.354369 ms | 0.100870 ms |
| P1 after | 31.377238 ms | 31.401287 ms | 0.101123 ms |

The midpoint point estimate favors r2a by 0.029966 ms/token (+0.0955%), while
P1 median drift is 0.033903 ms. The paired midpoint-minus-r2a median is
+0.018037 ms with bootstrap CI95 `[-0.051423,+0.053194]` ms; both individual
baseline comparisons also include zero. The decision is `inconclusive`, so the
device win is not promoted as an end-to-end win.

Key artifacts:

- `device-binary-equivalence-20260802.json` and
  `build-clean-f7fbb4e-20260802.json`: clean reconstruction and binary audit.
- `correctness-*.json`: measured/clean, B200/B300 and zero/nonzero-offset ABI
  matrices.
- `clean-so-graph-capture-manifest-20260802.json`: 8-rank clean-SO capture proof.
- `e2e-fixed-kv-aba-bootstrap-bs128-20260802.json`: fail-closed A-B-A analysis.
- `e2e-*-bs128-20260802.jsonl` and `e2e-*-protocol-20260802.json`: unchanged raw
  rows and per-arm contracts.
- `e2e-service-artifacts-20260802.json`: hashes for the full remote service logs.
