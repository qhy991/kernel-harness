# Task 01 A1 v2 preflight failure

Date: 2026-07-29 UTC

## Outcome

The immutable `a1-compiled-nk-v2` attempt launched on physical B200 GPU 0 and
advanced through bitwise correctness, eager target-only substitution, separate
stock/candidate graph capture, graph topology checks, and exact launch-geometry
checks for the first leaf workload. It then failed closed before codegen audit
or timing. The attempt and bundle remain consumed, preserved, and read-only.

- READY contract:
  `91841d0be591208bef5c8e038ab95d8ae23f808275275dd5b6f120e703fd4eb1`
- READY file SHA256:
  `8f4de4364782b227dfa12373b9a0d31ce87e62dbc3295c7b2f3931c7a718570c`
- Sealed bundle:
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/01-attn_fused_qkv_a_decode/a1-compiled-nk-v2/evidence/20260729T002219Z-32fa7deec04c`
- Failure:
  `linear_fused_qkv_a_decode_m16 eager and graph target identities differ`

## Root cause

The v2 parser correctly validated the semantic dimensions in both runtime
spellings, but a subsequent check still compared the complete demangled eager
name and mangled CUDA Graph name as raw strings. Those strings cannot be
identical even when they name the same kernel specialization.

## Broader audit and remediation

Commit `d4eb35edc045773eb74504e00daaa9a84344418d` canonicalizes both spellings
to a kernel-family and compiled-dimension record before comparing eager and
graph targets. It also canonicalizes DeepGEMM boolean template literals because
the installed generator spells `swap_ab=false` as integer `0`.

The complete post-graph codegen gate was then executed offline against the
sealed v2 cache. Both stock and candidate passed:

- exact 29-argument source ABI;
- expected dimensions `(0,0,0)` and `(0,2624,6144)`;
- identical `BM=32, BN=32, BK=128`, one-SM multicast, 24 stages, and 148 SMs;
- `tcgen05` one-CTA metadata with no two-CTA metadata;
- TMEM loads, TMA store, and TMA prefetch instructions.

The full CPU verifier passes, with JSON SHA256
`11b09de67b709bbdb80b8ad30b6a3c67c3b5048daeb8b66dcae3b9a450c1a791`.

The remediation is released as `a1-compiled-nk-v3` with a distinct cache root,
lease sentinel, READY contract, and one-attempt sentinel. The candidate,
denominator, workload, compiler settings, and timing contract remain unchanged.
Neither v1 nor v2 disclosed a timing result.
