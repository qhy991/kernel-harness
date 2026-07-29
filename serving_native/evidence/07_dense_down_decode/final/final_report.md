# Task 07 terminal report

## Disposition

**`no-replacement`**

Both independent buckets fail required eager performance gates. Production
remains stock/default-off, no production integration was performed, and the
unavailable external checkpoint lane cannot overturn a failed local gate.

## Target and reachability

The target is the live standalone sparse-layer shared-expert `down_proj`,
independently at M16 and M32 with N6144, K2048. The frozen boundary keeps the
BF16 caller input, production FP8 E4M3 activation and weight tensors, packed
int32 UE8M0 K128 scales, caller-owned BF16 output, stock quantizer,
gate-up/SwiGLU, streams/events, graph nodes, shared-owned routed merge, and all
non-target kernels.

Source tracing excludes early-dense, routed/grouped W2, fused-shared, and
prefill paths. The measured boundaries cover the packed leaf, BF16 apply,
standalone shared down projection, full shared-expert block, and reached
alternate-stream overlap/merge in eager and independently captured graph
modes.

## Bounded candidates

- Per-call DeepGEMM fixed N/K passed graph but failed eager for M16 and M32.
  The plan's condition for expanding to exact M/N/K was therefore not met.
- CUTLASS 4.2.1 swap-AB `128x16x128` and `128x32x128`, cluster `1x1x1`,
  are bitwise exact and advanced.
- `256x16x128` and `256x32x128` fault with fresh final cubins and are retained
  as rejected correctness attempts.

No adapter, transpose/copy, helper kernel, allocation, global state, runtime
autotune, faster host wrapper, candidate fallback, or stock delegation was
introduced.

## Correctness and final binary

The final adversarial matrix passes M16, M32, all five downstream boundaries,
and the fault matrix. It covers random, zero, ramp, extreme and saturation
inputs; every packed scale group and byte; first/last tiles; input and scale
mutation; NaN-poisoned caller output; immutability; non-default stream;
independent graph capture/replay; exact downstream merge; and fail-closed
negative cases.

For each valid 128-wide cubin, retained PTX contains
`tcgen05.mma.cta_group::1` and one-CTA TMEM allocation/deallocation with no
group-2 MMA. Retained SASS has `UTCQMMA` with TMEM operands, TMA loads/stores,
and zero `UTCQMMA.2CTA`; ELF has the one-CTA tcgen05 attribute and no two-CTA
attribute. Launch source fixes cluster `1x1x1`, resource records show no local
spill bytes, and graph capture has exactly one kernel node with no helper.

## Fair performance

Each result uses three independent same-process AB/BA series of 50 pairs. The
gate requires pooled, order-balanced, AB-median, and BA-median speedups to be
finite and at least 1.03 in every series.

| Boundary | M | Eager order-balanced | Graph order-balanced |
| --- | ---: | ---: | ---: |
| packed leaf | 16 | 0.9841 | 1.2343 |
| BF16 apply | 16 | 0.9916 | 1.2061 |
| shared down_proj | 16 | 0.9844 | 1.1952 |
| full shared block | 16 | 0.9442 | 1.0688 |
| reached overlap/merge | 16 | 0.9556 | 1.0744 |
| packed leaf | 32 | 0.9721 | 1.2412 |
| BF16 apply | 32 | 0.9882 | 1.2155 |
| shared down_proj | 32 | 1.0043 | 1.2161 |
| full shared block | 32 | 0.9737 | 1.0685 |
| reached overlap/merge | 32 | 0.9484 | 1.0706 |

All ten graph lanes pass and all ten eager lanes fail. Untimed CUPTI
diagnostics show genuine isolated-kernel speedups of 1.6954x at M16 and
1.7215x at M32, but device-only values are not promotional. Twenty identity
controls remain uncorrected, as required.

## Environment and limitations

Every CUDA command used the flexible launcher and physical GPU 2 or 3 with
Task-07-local caches. The corrected environment record proves the required
repository bases, B200 target, CUTLASS 4.2.1 provenance, staged and installed
binary identities, and more than 8 GiB free disk.

Only configuration metadata is cached for GLM-5.2 NVFP4; no immutable weight
shards or admitted TP8/DP8/EP8 run are available. This limitation is disclosed
but does not defer the terminal decision because both local M buckets already
fail. NCU was not invoked: feasibility exposed concrete correctness failures,
and no profiler question was needed to decide the bounded portfolio.

The authoritative machine-readable record is `terminal_summary.json`.
