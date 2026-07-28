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
| v6 | callable-owned canonical exact-apply V2 at `3fddde8...`, SGLang `1504696...` | accepted local evidence |

Thus there is no persisted stale-driver result to preserve or relabel. The
final auditor rejects both the stale identity and the intermediate
runner-owned construction counterfactually. Direct adversarial tests also send
both retired custom schemas to the inherited `serving_native/audit_result.py`
and require `valid=false` and `performance_gate_passed=false`.

## Why v6 is not stock versus stock

Every v6 result records `serving_native/runner.py`, canonical workloads, and
`compiled_nk_apply_candidate.py` as SHA-256-bound artifacts. The hashes match
the Git blobs at the recorded clean commit. The runner constructs only the
stock method/layer and pins both reference-control flags off.

The task callable constructs and caches a distinct method/layer, configures
only that candidate, and shares the exact BF16 input, packed weight, and
packed scale tensor objects. It enters
`attn_o_direct_nk_context(ForwardMode.DECODE, M)` around production
`Fp8LinearMethod.apply` and cannot call `runtime.reference`.

The runtime audit explicitly proves separate method/layer/runner objects,
shared tensor pointers, the exact stock function pointer, the bound candidate
weight/scale identities, and one actual compiled-N/K hit for each bucket.
`TARGET_VERIFY` and prefill produce zero hits. Every retained eager and graph
profile encodes dynamic `N=0,K=0` in the stock GEMM and fixed
`N=6144,K=16384` in the candidate GEMM. Stock versus stock cannot produce
those different launch identities.

The Git-bound source/runtime/kernel audit is
`evidence/gpu-bundle-20260728-v6/harness_identity_audit.json`.
