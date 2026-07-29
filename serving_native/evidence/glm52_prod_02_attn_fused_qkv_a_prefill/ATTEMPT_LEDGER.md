# Task 02 bounded attempt ledger

Date: 2026-07-29 UTC

Every performance lane below used three warmup pairs followed by three
independent same-process series of 50 alternating AB/BA pairs. A lane passes
only when pooled, order-balanced, AB-median, and BA-median estimators are all
finite and at least 1.03 in every series. Candidate-to-candidate comparisons
cannot rescue a stock-to-candidate failure.

## Mandatory route ledger

| Route | Exact delta | Result | Decision and rollback |
|---|---|---|---|
| A0 | Stock versus the same stock callable at leaf, apply and containing-region eager/graph boundaries | Six valid forced non-wins near 1.0x | Denominator accepted; no candidate claim. |
| A1 | Production packed ABI, `deep_gemm.fp8_gemm_nt(..., compiled_dims="nk")`; no PDL, scale, allocation-policy or non-target-kernel change | Leaf 1.209547x, apply 1.145978x, region 1.184792x pooled; every required eager series passed | Retained as the kernel frontier and integrated through the default-off SGLang layer-private path. |
| A2 | Exact `compiled_dims="mnk"` for M4096/N2624/K6144 | Stock-relative leaf 1.217411x, apply 1.156226x, region 1.171719x pooled; all passed | Separate 3x50 leaf/apply/region comparisons found that A2 did not beat A1 by 3% in every series. Rolled back to simpler A1. |
| A3 | One profile-justified same-source change: reduce useful persistent SM count from 148 to 128 | Stock-relative leaf 1.195309x pooled and correct | Separate 3x50 comparison did not beat A1 by 3% in every series. Rejected. No second source attempt was authorized because profiling exposed no new tractable single limiter. |
| B1-128 | Genuine CUTLASS 4.2.1 packed-scale two-SM `128x128x128` per-CTA tile, cluster `2x1x1` | Correct and bitwise; leaf 0.396813x pooled | Rejected as slower. |
| B1-256 | Genuine CUTLASS 4.2.1 packed-scale two-SM `128x256x128` per-CTA tile, cluster `2x1x1` | Correct and bitwise; leaf 0.621299x pooled | Rejected as slower. |
| B2 | At most two CUTLASS refinements, only if B1 was within 3% or profiling named a tractable single limiter | Not eligible | Both B1 tiles were far outside the 3% eligibility window. Profiling a globally slower implementation would not authorize a refinement, so the bounded route stopped. |

## A1 code generation and concrete NCU question

The retained A1 generated symbol changes only compiled dimensions from
`(0,0,0)` to `(0,2624,6144)`. Its launch remains grid `[148,1,1]`, block
`[256,1,1]`, cluster `[2,1,1]`, and 210,732 bytes dynamic shared memory. It
uses 54 registers, has no spill, emits 16
`tcgen05.mma.cta_group::2` PTX instructions and 16 `UTCQMMA.2CTA` SASS
instructions.

NCU was invoked only to answer whether A1 was limited by tensor/TMA throughput
or by the padded N-tail and persistent-wave schedule. The exact compiled-N/K
kernel measured 46.688 us, 12.48% achieved occupancy, 54 registers, no spills,
and 41.827 MB DRAM reads. Tensor activity was high, while PC sampling assigned
1,453 of 2,334 samples to long-scoreboard stalls and 474 to barrier stalls.
The source hotspots were barrier/TMA/imbalance related. This justified the
single A3 useful-SM experiment; A3's direct comparison rejected it.

## A3 same-source isolation and two-SM proof

The control and A3 modules came from the same pinned source tree. They were
loaded side-by-side with link isolation and distinct immutable JIT roots.
Mutating the A3 private module to `num_sms=128` did not change stock's
`num_sms=148`, tensor-core target 100, or PDL=false state. The same-source
control was bitwise.

A3 PTX SHA256 is
`9f14ae0c5b6ba81461f9a2403979972b05441a3fa232e5b0024d55417ef845a7`,
its SASS SHA256 is
`89617802fd09356674fe462ec4e1651ea424745ee8ff163e8532f42cd76fea4c`,
and its cubin SHA256 is
`46fd1c678c33be366222499100352cd6c903211fda3cacdeb6527c25f1590c93`.
It emits 16 `tcgen05.mma.cta_group::2` and 16 `UTCQMMA.2CTA`
instructions and launches actual two-CTA clusters.

## B1 implementation and two-SM proof

B1 is a genuine CUTLASS 4.2.1/CuTe SM100 kernel, not a relabeled DeepGEMM
configuration. It computes the transpose-equivalent formulation without a
physical transpose, loads the production packed K128 exponent bytes in-CTA,
uses TMA, TMEM, CLC/persistent scheduling and direct BF16 output, and uses no
scale workspace or adapter kernel. The fixed tail policy TMA-zero-fills the
last 64 A rows, supplies neutral invalid scales, and predicates the direct
store.

Both bounded tiles passed bitwise comparison across all 10,747,904 BF16 output
elements and preserved packed scales. Graph introspection proved:

- `128x128x128`: grid `[22,32,1]`, block `[256,1,1]`, cluster `[2,1,1]`,
  75 registers and no spill;
- `128x256x128`: grid `[22,16,1]`, block `[256,1,1]`, cluster `[2,1,1]`,
  165 registers and no spill.

The generated portfolio contains 12 `tcgen05.mma.cta_group::2` PTX
instructions, zero group-1 MMA instructions, 12 `UTCQMMA.2CTA` SASS
instructions, two-CTA TMA instructions, and CLC instructions. Independent
graph captures had one kernel node, actual cluster geometry, stable pointers,
input-mutation replay, poison overwrite, and no forbidden node.

## Production integration revisions

Integration was intentionally tuned at the required containing boundaries,
not inferred from the private A1 leaf result.

| Revision | Source identity | Observation | Disposition |
|---|---|---|---|
| Generic integrated custom-op wrapper | candidate SHA `933b08ad...`, `fp8_utils.py` SHA `bb964acf...` | Leaf pooled 0.991014x | Rejected; the generic host wrapper erased the kernel gain. |
| Direct helper before cached harness/context proof | candidate SHA `89bae093...`, `fp8_utils.py` SHA `4cc6c870...` | Leaf 1.189168x; apply 1.076438x but series-1 AB 1.026720x; region 1.100072x but series-3 AB 1.026538x | Rejected at the failed required series. |
| Cached workload/context proof | candidate SHA `99e509e0...`, `fp8_utils.py` SHA `4cc6c870...` | Leaf 1.177977x and apply 1.072499x passed; region 1.072813x but series-1 AB 0.985420x | Rejected. |
| Remove duplicate ABI validation inside the already prevalidated bound path | candidate SHA `99e509e0...`, `fp8_utils.py` SHA `58657c2c...` | Preliminary dirty-tree leaf/apply passed. The first clean region execution passed; all clean required lanes were then retained. | Selected. |

The final source differs from the failed region source by the recorded
`fp8_utils.py` hash. No failed required series was rerun to rescue the same
source. One batched clean invocation used a nonexistent apply workload alias
after a valid clean leaf completed; it stopped before any apply CUDA launch.
That CLI typo is not a candidate result, and the already valid leaf was not
rerun for it.

## Adversarial-probe history

Probe schema v1 passed every executed bitwise/pattern/tail/poison/stream check
but returned false because its mutation touched only one low-significance
scale group and BF16 rounding left the output unchanged. This was a probe
design failure, not a kernel mismatch. Schema v2 mutates all 48 K128 groups;
it passed and proved the output changes while stock and candidate remain
bitwise. Both artifacts are retained and hashed rather than deleting the v1
negative evidence.
