# Historical evidence audit

Goal 00 inspected the two plan-named prior campaigns read-only and ported only
validated contract ideas.

## Goal 16 CUDA Graph/schema work

Read-only source:
`/home/qinhaiyan/glm52-goal-runs/16-indexer_score_decode/kernel-harness`.

Reviewed commits:

- `ee68dc0`: initial schema-v2/CUDA Graph work plus indexer-specific changes.
- `c2b2532`: top-k set-equivalence work, not relevant to the O-projection
  contract.
- `9029b37`: corrected capture-order protocol and profiler commands.

The goal-16 report marks its first campaign superseded because profiler
commands failed and capture order biased the comparison. No number or artifact
from that campaign is reused. Goal 00 ports only the corrected independent
R→C/C→R capture concept, strengthens it to four live captures per series with
round-robin sample binding, and validates it in the fresh campaign documented
here. Indexer-specific code and claims were not ported.

## Goal 13 exact O-prefill workload

Read-only source:
`/home/qinhaiyan/glm52-goal-runs/13-o_proj_prefill/kernel-harness`.

Reviewed commit `9e35800`, which established the exact packed O-projection
prefill workload:

```text
M=4096, N=6144, K=16384
packed int32 UE8M0 activation and weight scales
```

That workload definition was added to the canonical serving-native registry.
No prior performance number was carried forward; the fresh identity smoke
measured it again under the V2 contract.

## Disposition

Historical paths were not modified. They serve only as design provenance.
Goal 00 cites exclusively the clean-source CPU report and the fresh
scheduler-wrapped identity campaign under
`serving_native/evidence/00_serving_native_v2_contract/`.
