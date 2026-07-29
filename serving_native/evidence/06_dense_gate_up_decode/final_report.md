# Task 06 final report

## Disposition

**`no-replacement`**

The mandatory CUTLASS/CuTe/DeepGEMM one-SM packed-scale gate-up route (B1) and
the true one-SM gated-dual-GEMM plus exact SwiGLU route (B2) were implemented,
built, disassembled, and validated on B200 for M16 and M32. Both routes pass
the final correctness matrix, including scale-group sensitivity, graph replay,
non-default stream execution, poisoned output ownership, changed inputs, and
fail-closed ABI probes.

They do not pass the performance contract. A bucket may be promoted only when
every pooled, AB-median, BA-median, and order-balanced estimator in each of
three independent series is at least `1.03x` for every required eager and
independently captured CUDA Graph boundary. Both buckets fail mandatory local
lanes:

| Bucket | Required failing lanes |
|---|---|
| M16 | B1 leaf eager; B1 leaf graph; B2 enlarged gate-up-plus-SwiGLU graph |
| M32 | B1 leaf eager; B1 leaf graph; B2 enlarged gate-up-plus-SwiGLU graph; standalone shared-prefix graph |

The most important negative result is the true fused boundary. In CUDA Graph
mode B2 reaches only `0.876950x` pooled / `0.894305x` order-balanced at M16 and
`0.821885x` pooled / `0.824458x` order-balanced at M32 against the required
stock GEMM **plus** stock activation denominator. The fused implementation was
never compared only to the stock GEMM for promotion.

## What was proved

- Exact fixed buckets: BF16 caller input, FP8 E4M3 activation and merged
  gate/up weight, packed-int32 UE8M0 K128 scales, `K=6144`, physical
  `N=4096`, BF16 gate-up output, and BF16 SwiGLU `N=2048`.
- Exact gate/up order: weight rows `[0,2048)` are gate and
  `[2048,4096)` are up.
- B1 consumes the existing packed scale tensors and writes caller-owned BF16
  `[M,4096]` directly.
- B2 reuses the activation tile, holds gate and up in disjoint TMEM regions,
  evaluates `gate / (1 + exp(-gate)) * up` in FP32, converts once, and writes
  caller-owned BF16 `[M,2048]`.
- B2 has one graph kernel; stock has DeepGEMM plus FlashInfer
  `act_and_mul`. No BF16 `[M,4096]` intermediate, activation helper launch,
  repack, copy, allocation, or workspace exists in the candidate.
- Every retained candidate cubin contains one-CTA tcgen05 metadata and no
  `UTCQMMA.2CTA`; the selected stock cubins are independently proved two-CTA.
- The production quantizer, caller stream, output ownership, merged weight
  layout, packed scales, activation semantics, and non-target source paths were
  not replaced.
- All 32 final performance results pass the independent auditor, have no
  fallback/reference delegation, and have no late JIT or artifact mutation.
  Stock-vs-stock order-balanced controls span `0.966349x` to `1.024337x` with
  median `1.008137x`.

## Reachability limitation

The SGLang source chain proves that this shape belongs to a standalone sparse
layer shared expert, not the early dense MLP or routed W13. The cached
GLM-5.2 configuration proves the model dimensions and exact unclamped SiLU
semantic mode. This host has no checkpoint weight shards and only four B200s,
so it cannot prove immutable checkpoint-backed TP8/DP8/EP8 SBO reachability.
The alternate-stream test is correctly classified as synthetic diagnostic
evidence only.

That external limitation cannot upgrade or defer this result: required local
performance gates already fail.

## Production state

No SGLang production integration or dispatch was performed. The changes add
only explicit, dedicated Task 06 experimental APIs that are unreachable from
the stock API. `glm52_opt` and model dispatch are unchanged. Production
therefore remains stock/default-off, and an explicit Task 06 candidate request
cannot silently fall back to stock.

The exact SGLang source was committed locally as
`32165c92ec2a80e46db99e27430c4b7554379d9a`. Raw GPU results were captured
before that commit while the worktree held the same source bytes; their
artifact hashes match the committed files listed in `source_manifest.md`.

The authoritative machine-readable disposition is
`terminal_summary.json` (SHA256
`2bd03c34e35a7006ba78f8564c7e5ef4bb20a6c38816f43c1addfc4bdb96f8a3`).
The authoritative final correctness record is
`correctness_matrix_final.json` (SHA256
`87e605a0196809a389e7d89d6ce72f24b7f59c4c970628665aa8b1af1a12c574`).
