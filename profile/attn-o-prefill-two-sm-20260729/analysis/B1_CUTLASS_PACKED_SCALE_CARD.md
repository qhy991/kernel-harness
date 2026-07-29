# B1 CUTLASS 4.2.1 packed-scale two-SM mechanism card

## Scope and pinned basis

- Promotional bucket only: rank-local attention `o_proj` prefill
  `M=4096, N=6144, K=16384`.
- Caller/input contract: BF16 caller input, production group-128 FP8 E4M3
  quantizer, FP8 E4M3 weight, packed-int32 UE8M0 activation and weight
  scales, and BF16 output.
- CUTLASS basis: pinned 4.2.1 revision
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, tree
  `5b393769cfb402384cb360823af13dd615ba1048`.
- Mainloop basis:
  `MainloopSm100TmaUmmaWarpSpecializedBlockwiseScaling` selected by
  `KernelScheduleSm100Blockwise`. This is CUTLASS's software-blockwise
  K-partial accumulation path, not the native MXFP8 scale-factor layout.

## Single mechanism

CUTLASS 4.2.1's stock software-blockwise mainloop accepts FP32 scale
tensors and cp.async-copies them to shared memory. Task 05 already supplies
the semantically complete scales as four UE8M0 exponent bytes in each int32
word:

`packed[row + rows * (k128 / 4)] >> (8 * (k128 % 4))`.

The candidate changes only the scale-producer warp inside the same CUTLASS
mainloop. Each participating lane reads the required packed word and writes
the legal shared-memory FP32 scale slot using exact power-of-two
materialization (`uint32(byte) << 23`). The existing K128 partial
accumulation, TMA A/B loads, CLC scheduler, two-SM UMMA/TMEM ownership,
epilogue, and output store remain CUTLASS.

There is no helper launch, external scale expansion, layout transform,
transpose/copy, workspace adapter, persistent allocation, global dispatch
state, or stock fallback. The only allocation is the unchanged production
BF16 output allocation already performed at the reached wrapper seam.

## Compile-feasibility portfolio

Every retained configuration must compile and instantiate for the exact
descriptor before timing:

1. Direct `D = X @ W^T`, tile `128x256x128`, static cluster `2x1x1`,
   explicitly requesting the two-SM mainloop and epilogue schedules. This is
   a legality probe because CUTLASS's published support matrix associates
   this MMA tile with one-SM operation.
2. Direct `D = X @ W^T`, tile `256x128x128`, static cluster `2x1x1`,
   explicit two-SM schedules.
3. Transpose-equivalent `D^T = W @ X^T`, tile `256x128x128`, static cluster
   `2x1x1`, with column-major D addressing that writes the original
   row-major output storage directly. No physical transpose is permitted.

An additional orientation is allowed only if one of these static forms
fails and compiler evidence proves a distinct legal mapping.

## Proof and stopping rules

For every compiled candidate, retain source, compiler log, cubin, PTX, and
final-binary hashes. A timing-eligible two-SM candidate must prove:

- `tcgen05.mma.cta_group::2` in PTX;
- `UTCQMMA.2CTA` in final SASS;
- an actual `[2,1,1]` cluster launch;
- two-CTA TMEM metadata/allocation;
- exactly one graph kernel node and no helper launch;
- registers, shared memory, stack, local memory, spills, and occupancy.

Correctness is checked against same-process current-source stock before
timing. The first leaf measurement is eager and order-balanced. A candidate
more than 10% slower stops unless one concrete NCU question identifies a
bounded limiter. A candidate within 3% or with such a limiter may receive at
most two profiler-justified B2 refinements. Promotion still requires every
per-series pooled, order-balanced, AB, and BA estimator to be at least 1.03
at leaf, `Fp8LinearMethod.apply`, and the containing O-projection
RowParallel eager boundary, plus semantic graph liveness and all production
acceptance gates.

## Observed final evidence

The first direct 128x256 runtime probe exposed a correctness bug before any
timing: the scale producer used full two-SM UMMA-tile scale counts for each CTA
and overwrote shared memory. The corrected source derives per-CTA M/N scale
counts from `CtaShape_MNK`. A separate initial build-preparation failure was a
missing CUTLASS `tools/util/include` path. Neither event produced candidate
timing. One accidentally inherited bulk DeepGEMM precompile was interrupted
before candidate launch and is retained as infrastructure history, not as a
variant.

All three corrected, final binaries use CUTLASS 4.2.1 revision
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, retain `compute_100a` PTX next
to `sm_100a` SASS, pass the exact packed ABI, and use zero workspace:

| Variant | Final `.so` SHA256 | Runtime grid / cluster | Registers | Stack | Spill stores / loads | Dynamic smem |
|---|---|---|---:|---:|---:|---:|
| direct 128x256 | `bd5eef1fc22e7c8a252cf9a5e211f64c9d53c9ca77e041af6cbdf798db729148` | `48x32x1 / 2x1x1` | 168 | 200 B | 208 / 196 B | 224,768 B |
| direct 256x128 | `ccd2666db2dc1fc1b2f0b81f6a08ba9badbc8541723bf1fd774b56a53aa1c5bf` | `32x48x1 / 2x1x1` | 168 | 200 B | 208 / 196 B | 222,720 B |
| transpose-equivalent 256x128 | `153358dc5363915db04a81e5640e128d5b89da49b17f4674d5d1858c78a57e3d` | `48x32x1 / 2x1x1` | 168 | 8 B | 16 / 4 B | 223,232 B |

Each final PTX contains one two-CTA TMEM allocation, four
`tcgen05.mma.cta_group::2` loop instructions, one two-CTA deallocation,
eleven CLC operations, and four two-CTA TMA tensor loads. Each final SASS
contains four `UTCQMMA.2CTA` instructions. Runtime graph introspection closes
the launch proof independently: all six candidate captures per variant contain
exactly one kernel node on a non-default stream, actual cluster `[2,1,1]`, no
forbidden node, and no helper launch.

Random, zero, ramp, extreme-finite, quantization-boundary, and packed-exponent
boundary cases pass against same-process stock for all three variants.
Activation, weight, and packed-scale tensors remain bitwise unchanged; poisoned
BF16 outputs are fully overwritten. Four sampled FP64 blockwise diagnostic
oracles per case round exactly to both stock and candidate BF16 values.

The first permitted eager leaf screen is a decisive non-win:

| Variant | Candidate median | Stock median | Per-series median speedups | Minimum pooled/order-balanced/AB/BA estimator |
|---|---:|---:|---|---:|
| direct 128x256 | 1.582048 ms | 0.411136 ms | 0.303501, 0.238026, 0.307956 | 0.204535 |
| direct 256x128 | 1.521856 ms | 0.375120 ms | 0.280115, 0.228160, 0.289548 | 0.210688 |
| transpose-equivalent 256x128 | 1.111296 ms | 0.450368 ms | 0.393616, 0.331649, 0.504840 | 0.312185 |

The diagnostic graph minimum estimators are respectively 0.162352, 0.171327,
and 0.252500. Since every eager tile is more than 10% slower than stock, B1
stops at leaf exactly as planned. There is no surviving CUTLASS route, no
concrete profiler question, no NCU invocation, and no B2 refinement.
