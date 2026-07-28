# Harness false-identity disposition

## Blocker finding

The reported defect was real in the discarded untracked
`validation_driver.py`: one `Fp8LinearMethod` stayed stock on both sides, a
layer marker could not change `Fp8LinearMethod.apply`, legacy forward mode did
not publish the private task context, and the route audit referenced the
removed `_should_use_glm52_attn_o_decode_direct_nk` symbol. No output from that
driver is admissible.

The driver and obsolete route-audit file are absent. An exhaustive task-cache
inventory found zero benchmark commands or artifact records naming them and
zero result documents using either retired schema:

- `glm52-goal27-v2-validation-v1`;
- `glm52-goal27-v2-graph-profile-v1`.

## Bundle dispositions

| Bundle | Harness identity | Disposition |
|---|---|---|
| v1 | canonical serving-native V2, distinct apply source and fixed-N/K kernel identity | rejected: exact-layer eager M32 regressed |
| v2 | canonical serving-native V2, distinct apply source and fixed-N/K kernel identity | rejected: exact frozen `c1c48c3...` ancestry absent |
| v3 | schema-valid serving-native V2 at `30c5ad24...`, exact frozen ancestry | historical only: candidate construction was runner-owned |
| v4 | callable-owned canonical exact-apply V2 | rejected: eager M32 series 2 was 0.9940x |
| v5 | current results written into a directory containing older files | rejected as mixed output |
| v6 | callable-owned schema-v2 exact-apply at `3fddde8...` | preserved byte-for-byte; not rewritten by v7 |
| v7 | exact-dispatch schema-v2 exact-apply at `19e0733...`, SGLang `1504696...` | diagnostic only: M32 eager fails the 1.03 campaign gate |

Thus there is no persisted stale-driver result to preserve or relabel. The
final auditor rejects the stale identity and intermediate runner-owned
construction counterfactually while leaving the committed v6 artifact
unchanged. Direct adversarial tests also send
both retired custom schemas to the inherited `serving_native/audit_result.py`
and require `valid=false` and `performance_gate_passed=false`.

## Why v7 is not stock versus stock or an internal fallback

Every v7 result records `serving_native/runner.py`, canonical workloads, and
`compiled_nk_apply_candidate.py` as SHA-256-bound artifacts. The hashes match
the Git blobs at the recorded clean commit. The runner constructs only the
stock method/layer and pins both reference-control flags off at import, before
candidate loading, and before runtime imports.

The task callable constructs and caches a distinct method/layer, configures
only that candidate, and shares the exact BF16 input, packed weight, and
packed scale tensor objects. It enters
`attn_o_direct_nk_context(ForwardMode.DECODE, M)` around production
`Fp8LinearMethod.apply`, requires the exact
`deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch` pointer, and
cannot call `runtime.reference`.

The runtime audit explicitly proves separate method/layer objects, shared
x/weight/scale pointers, the exact stock and candidate function pointers,
SM100 packed-UE8M0 plus `compiled_dims` capability, zero internal stock
fallback and one actual compiled-N/K hit for each DECODE bucket.
`TARGET_VERIFY` and prefill each produce zero hits and exactly one stock
fallback. The audit binds the distinct compiled-N/K cache identity. Every
retained eager and graph profile encodes dynamic `N=0,K=0` in the stock GEMM
and fixed `N=6144,K=16384` in the candidate GEMM. Stock versus stock or an
internal candidate fallback cannot produce those observations.

The Git-bound source/runtime/kernel audit is
`evidence/gpu-bundle-20260728-v7/harness_identity_audit.json`.
It proves route nonidentity only. The inherited
`apply_m32_eager.json` performance aggregate is false, so the bundle cannot
promote despite this identity proof.
