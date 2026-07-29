# GLM-5.2 Task 05 final report

Date: 2026-07-29

Disposition: **no-replacement** for rank-local attention `o_proj` prefill at
`M=4096, N=6144, K=16384` on NVIDIA B200.

No candidate passed the first required leaf performance gate. SGLang therefore
remains at exact campaign base
`0a723222cf653758dcf5ad677453b226f1981444` plus a documentation-only commit.
No production kernel, selector, flag, registry entry, quantizer, graph node,
stream, allocation, collective, or default changed.

## Scope and governing evidence

This result applies only to the production-packed bucket:

- BF16 caller input `[4096, 16384]`;
- FP8 E4M3 activation `[4096, 16384]`;
- FP8 E4M3 weight `[6144, 16384]`;
- packed int32 UE8M0 K128 activation scales `[4096, 32]`, stride
  `[1, 4096]`;
- packed int32 UE8M0 K128 weight scales `[6144, 32]`, stride `[1, 6144]`;
- BF16 output `[4096, 6144]`.

Before source changes, the Task 05 plan, V2 common rules, environment audit,
older production contract, Task 00 contract evidence, Task 27 O-projection
decode evidence, and every Goal 13 artifact named by the plan were read and
hash-audited. `PRIOR_EVIDENCE_AUDIT.md` records the exact identities.

The following Goal 13 experiments are conclusive inherited negatives and were
not rerun, renamed, combined, or presented as current work:

- `compiled_dims="nk"` and `"mnk"`;
- PDL disabled;
- process-global SM-count mutation;
- 148-to-144 SM ownership;
- six-to-five pipeline stages.

Historical measurements constrained the search only. Every timing number in
this report is from the current Task 05 checkout and current-source stock
denominator.

## Current production reachability

A fresh wrapper-leased B200 process reached the exact current path:

```text
GlmMoeDsaAttention.forward
  -> RowParallelLinear model.layers.0.self_attn.o_proj
  -> Fp8LinearMethod.apply
  -> group-128 FP8 quantizer with column-major packed UE8M0 scales
  -> deepgemm_w8a8_block_fp8_linear_with_fallback
  -> registered SGLang DeepGEMM custom op
  -> deep_gemm.fp8_gemm_nt
  -> caller-provided BF16 output storage
```

The runtime trace counts exactly one RowParallel forward, quantizer, apply,
packed dispatcher, custom op, SGLang DeepGEMM entry, DeepGEMM leaf, output
preparation, and stock launch. It counts zero Triton fallback, all-reduce, and
quantized all-reduce calls. The selected callable is exactly
`sglang.srt.layers.quantization.fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback`.

All hops used the same non-default CUDA stream. The returned tensor aliases the
prepared BF16 output buffer, the caller input, weight, and packed weight scales
remain immutable, and a leaf replay is exact.

The reached O projection is rank-local DP-attention topology:

- prefix `model.layers.0.self_attn.o_proj`;
- `RowParallelLinear`, `input_is_parallel=True`;
- attention TP size one and local K16384/N6144;
- `reduce_results=False`, no bias, and no row-parallel collective;
- no relabeling of the one-GPU runtime probe as absent multi-rank
  communication proof.

Static current-mode resolution independently proves that normal TP8 and
TP8/DP8 production prefill are eager: normal prefill uses a disabled graph
backend and DP8 prefill is also disabled. An explicitly registered
breakable-graph TP8 mode was retained only as a diagnostic. Therefore eager
leaf, apply, and containing RowParallel boundaries are promotional; graph
performance is diagnostic, while graph semantic liveness remains required.

The complete reachability and mode records are
`artifacts/runtime/current_runtime_reachability.json` and
`artifacts/runtime/current_mode_resolution.json`.

## Environment and stock identity

The measured GPU is an NVIDIA B200, compute capability 10.0, with 148 SMs and
approximately 183 GiB visible memory. The recorded stack includes driver
610.43.02, CUDA 13.2/NVCC 13.2.78, PyTorch 2.11.0+cu130, Triton 3.6.0,
SGLang 0.5.15, `sgl-deep-gemm` 0.1.4, Nsight Compute 2026.1.1, Nsight Systems
2025.6.3, CMake 3.31.10, and Ninja 1.11.1. All CUDA work used
`with_flexible_gpu.sh` and task-local caches.

The reached DeepGEMM worker configuration is PDL=true and 148 SMs. Its exact
generated source SHA256 is
`c4abf34ff496c7ba655ab5fb3b30ddcfca5efe33142d7f14efe349946bc4dd2c`.
The selected recipe is swap-AB `240x128x128`, static cluster `1x2`, six
stages, PDL=true, and 148 SMs.

Two no-edit current-source reproductions were built from immutable DeepGEMM
commit `731e7c7a97d269e4b9f482ea18d0e709a948f293`. The reached and independent
sources are byte-identical. Their cubin containers differ only because NVCC
assigned cache-specific internal names to anonymous constant/global objects;
their cuobjdump executable SASS is byte-identical with SHA256
`37566754c4adadc5e8a44b5aeb9249040cd62fbed538b12d0ef30d130dc20ec8`.
Their resources and launch configuration are identical: 42 registers, zero
stack/local/spills, 1,024 bytes static shared memory, 208,684 bytes dynamic
shared memory, and one CTA per SM. Both contain 90 `UTCQMMA.2CTA`, 22
`UTMALDG`, four `UTMASTG`, and no one-CTA tensor-core substitute.

## Same-process controls

Every retained result uses shared physical tensors and output storage in one
process, alternating AB/BA order, three independently seeded series, and the
same stream, warmup, allocation, cache state, and timing boundary. Full lanes
use ten pairs per series. Each series recomputes pooled median, order-balanced,
AB-median, and BA-median estimators.

Final stock-versus-stock controls pass correctness, fresh-input, poison,
immutability, accounting, stable-pointer, non-default-stream, graph replay,
and strict source-file audits at leaf, apply, and real RowParallel boundaries.
They are always classified as identity non-wins. Eager per-series minimum
estimators were:

| Boundary | three series |
|---|---|
| packed leaf | 0.995578, 1.003469, 0.998170 |
| `Fp8LinearMethod.apply` | 1.002789, 0.976073, 0.978184 |
| RowParallel containing region | 0.960725, 0.951020, 0.969917 |

The containing-region identity spread makes that lane unsuitable for rescuing
a marginal candidate. It cannot affect this disposition because every actual
candidate already fails at leaf. Graph identity controls also pass semantic
liveness at all three boundaries.

The exact current-source stock reproduction is likewise a strict non-win. Its
leaf series minima are 0.982878, 0.979724, and 0.998393. Apply and containing
controls were retained rather than promoted; their minima are 0.954307 and
0.859950 respectively. Diagnostic graph controls remain near identity. These
controls establish source and binary reproducibility, not a candidate speedup.

The final bundle audit discovered that 12 earlier A0/current-source result
documents referenced support files which changed after capture. Those
documents are excluded from the bundle and from every claim. The permitted
stock/identity controls were rerun against final bytes; all 20 retained result
documents now pass strict file verification.

## DeepGEMM bounded route

KernelWiki and final PTX/SASS/resource evidence selected two adjacent
current-source mechanisms without repeating historical negatives.

The first changed only the stock M tile from 240 to the exact-divisor 256,
retaining N128/K128, the cooperative cluster, six stages, PDL, and 148 SMs.
NVCC reached the intended instantiation but its static TMEM assertion reports
524 aligned columns, exceeding the 512-column limit. It is compile-ineligible
and was never launched or timed.

The second changed only exact-call useful ownership from 148 CTAs/74
two-CTA clusters to 146 CTAs/73 clusters. This is a per-kernel local constant,
not the forbidden process-global or historical 144-SM experiment. The stock
process remained PDL/148.

The local146 candidate is bitwise-correct and launches exactly 146 CTAs with
block 256 and cluster `2x1x1`. Its final binary retains 90
`tcgen05.mma.cta_group::2` PTX instructions, 90 `UTCQMMA.2CTA` SASS
instructions, the same TMA/TMEM classes, 42 registers, and zero
stack/local/spills. Its full eager leaf series minima are:

| series 1 | series 2 | series 3 |
|---:|---:|---:|
| 0.980459 | 0.993494 | 0.986920 |

All are below 1.03. The graph diagnostic is also a non-win. The route stops at
leaf; no A2 slot is eligible.

## Genuine CUTLASS 4.2.1 two-SM route

The mandatory independent implementation is based on pinned CUTLASS 4.2.1
revision `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`. CUTLASS's software
blockwise mainloop normally accepts FP32 scales. The Task 05 patch changes only
its scale-producer warp: it loads the existing K-major packed int32 word,
extracts the requested UE8M0 exponent byte, and writes the exact
`byte << 23` FP32 power of two into the existing CTA-local scale slot.

The existing K128 partial accumulation, TMA A/B transfer, CLC scheduler,
two-SM UMMA/TMEM ownership, epilogue, and direct BF16 store remain CUTLASS.
There is no external scale transform, helper kernel, physical transpose,
output copy, workspace, allocation, persistent state, or stock fallback.

All three plan-required orientations compile and pass random, zero, ramp,
extreme-finite, quantization-boundary, and packed-exponent correctness cases.
Inputs and scales remain bitwise unchanged and poisoned BF16 output is fully
overwritten.

| Variant | runtime grid | cluster | final two-SM proof | minimum eager estimator |
|---|---|---|---|---:|
| direct 128x256 | 48x32x1 | 2x1x1 | 4 PTX group-2 MMA / 4 `UTCQMMA.2CTA` | 0.204535 |
| direct 256x128 | 32x48x1 | 2x1x1 | 4 PTX group-2 MMA / 4 `UTCQMMA.2CTA` | 0.210688 |
| transpose-equivalent 256x128 | 48x32x1 | 2x1x1 | 4 PTX group-2 MMA / 4 `UTCQMMA.2CTA` | 0.312185 |

Every PTX also contains one two-CTA TMEM allocation/deallocation, four
group-2 TMA tensor loads, and eleven CLC operations. Graph introspection proves
one and only one candidate kernel node, actual cluster `2x1x1`, a non-default
stream, two-CTA TMEM, and no helper launch.

The plan-authorized first screen is three series by two alternating pairs.
Every tile is much more than ten percent slower than stock, so B1 stops at
leaf. Diagnostic graph minima are 0.162352, 0.171327, and 0.252500. No B2
refinement slot is eligible.

## Profiler decision

Nsight Compute was reserved for one concrete unresolved profiler question.
The M256 route is statically illegal, local146 fails three full leaf series,
and each CUTLASS route is decisively slower while final PTX, SASS, resource,
cluster, TMEM, and launch evidence already identifies its mechanism. No route
enters the refinement window and no bounded profiler question remains.
Therefore NCU was not invoked for a current Task 05 candidate.

## Terminal rationale

Promotion requires every estimator in every series to be at least 1.03 at
leaf, apply, and the containing RowParallel eager boundary, plus graph semantic
liveness and production acceptance. A failed leaf series cannot be rescued by
another boundary, an aggregate, a favorable order, graph-only timing, or a
candidate-to-candidate comparison.

The DeepGEMM candidate fails all three full leaf series. The strongest CUTLASS
candidate has a minimum estimator of only 0.312185. Consequently there is no
locally eligible candidate to install or take to external acceptance.

This is an honest terminal `no-replacement`, not an external-acceptance
candidate. The exact eight-B200 stock reachability recipe is retained in
`EXTERNAL_ACCEPTANCE.md` for a future, independently gated source hypothesis;
there is deliberately no current candidate arm.

Rollback is a no-op: retain stock SGLang and keep `SGLANG_GLM52_OPT=0`.
