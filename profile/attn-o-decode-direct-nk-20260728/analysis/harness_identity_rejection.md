# Harness false-identity disposition

## Blocker finding

The reported defect was real in the discarded untracked
`validation_driver.py`: one `Fp8LinearMethod` stayed stock on both sides, a
layer marker could not change `Fp8LinearMethod.apply`, legacy forward mode did
not publish the private task context, and the route audit referenced the
removed `_should_use_glm52_attn_o_decode_direct_nk` symbol. No output from that
driver is admissible.

## Artifact inventory

The driver and obsolete route-audit file are absent. An exhaustive task-cache
inventory found zero benchmark commands/artifact records naming them and zero
result documents using either retired schema:

- `glm52-goal27-v2-validation-v1`;
- `glm52-goal27-v2-graph-profile-v1`.

The cache bundles have these separate dispositions:

| Bundle | Harness identity | Disposition |
|---|---|---|
| v1 | canonical serving-native V2, distinct apply source and fixed-N/K kernel identity | rejected performance attempt: exact-layer eager M32 regressed |
| v2 | canonical serving-native V2, distinct apply source and fixed-N/K kernel identity | rejected integration attempt: exact frozen `c1c48c3...` ancestry absent |
| v3 | canonical serving-native V2 at `30c5ad24...`, exact `c1c48c3...` ancestry | retained accepted local evidence |
| v4 cache fragment | different runtime-only experiment, no eight V2 results, runtime `pass=false` | rejected; never cited |

Thus there is no persisted stale-driver GPU result to preserve or relabel.
The new auditor rejects the stale identity counterfactually and makes the same
mistake fail closed in future bundles. A direct adversarial test also sends
both retired custom schemas to the inherited `serving_native/audit_result.py`
and requires `valid=false` and `performance_gate_passed=false`.

## Why v3 is not stock versus stock

Every v3 result records `serving_native/runner.py` and the appropriate
`compiled_nk_*_candidate.py` as SHA-256-bound artifacts. The hashes match the
Git blobs at the recorded clean commit. The exact-apply source constructs
separate stock and candidate methods/layers, configures only the candidate,
and gives both layers the same weight/scale objects. Reference selects
`stock_layer`; candidate selects `candidate_layer` and enters
`attn_o_direct_nk_context(ForwardMode.DECODE, M)` around `apply`.

The original compact runtime audit reports a private runner and one actual
compiled-NK leaf hit for each bucket. More decisively, every retained eager and
graph profile encodes dynamic `N=0,K=0` in the stock GEMM and fixed
`N=6144,K=16384` in the candidate GEMM. Stock versus stock cannot produce
those different device launch identities.

The follow-up live audit in
`evidence/harness-identity-audit-20260728-v1/` expands the compact assertion
into every constituent pointer/tensor/context check and passes on B200 for
both buckets.
