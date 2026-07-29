# Task 31 CPU prelaunch record

Task 31 measures the exact GLM-5.2 decode router-logit production interface:
contiguous BF16 `[M, 6144]` times stored contiguous BF16 `[256, 6144]`, with
newly allocated contiguous FP32 `[M, 256]` output for independent `M=16` and
`M=32` buckets. The stock denominator is frozen before SGLang import as
`torch.mm(x, weight.t(), out_dtype=torch.float32)` through
`linear_bf16_fp32`; candidate measurements enter through the production
`router_linear_bf16_fp32` dispatcher and never call the CuTe kernel directly.

The default-off candidate portfolio is deliberately bounded to four one-SM
CuTe-DSL tactics:

| Tactic | CTA tile | AB stages |
|---|---|---:|
| A | `64x8x128` | 8 |
| B | `64x16x128` | 8 |
| C | `64x32x128` | 6 |
| D | `128x8x128` | 6 |

Every `(M, tactic)` must first pass eight adversarial input patterns, a CPU
FP64 oracle comparison, exact TopK ID/order comparison, exact-tie
lowest-expert-ID ordering, output ownership/layout checks, eager leaf and
GEMM-to-stock-TopK event substitution, independent CUDA Graph captures,
changed-input replay, poisoned-output replay, deterministic replay, and
generated MLIR/PTX/CUBIN topology inspection. The topology gate requires
SM100, one-CTA-group tcgen05, no two-CTA attribute, TMA loads/stores, and an
FP32 store path. A failed proof receives no candidate timing.

The immutable portfolio driver then freezes the complete task-local compiler
cache, runs eight stock-versus-stock identity lanes, and evaluates each
eligible tactic over leaf eager, leaf graph, containing-region eager, and
containing-region graph lanes. Each lane uses exactly three independent
series of 50 alternating AB/BA pairs. Pooled, order-balanced, AB-median, and
BA-median estimates must all be finite and at least `1.03x` in every series.
The winner for each M bucket is the passing tactic with the largest minimum
estimate across all four lanes and all series.

CPU-only validation before the source freeze:

- 30 focused Task 31 tests passed, including fake end-to-end fault injection;
- the central verifier passed 29 contract tests, 20 router tests, 10 portfolio
  tests, both harness self-tests, source compilation, task projection,
  knowledge checks, and diff checks;
- the central verifier's non-strict historical pointer audit reported only
  the expected absence of `runs/index.jsonl` in this isolated worktree;
- Ruff and `git diff --check` passed for the Task 31 source set;
- SGLang source head is
  `68794cddacc21a92215a7d51b8b8d2680662991c` and is clean.

The content-addressed READY record is created only after the final
Kernel-Harness commit is clean. It binds both repository heads, every source
listed by the driver, the exact Python and CUDA tools, and complete
distribution-tree identities for CuTe-DSL 4.5.2 and CUDA Python 13.3.1. GPU
work is allowed only under the inherited scheduler lock and the exact Task 31
lease sentinel. Production dispatch remains off unless the evidence bundle
passes local audit and later checkpoint-backed external acceptance.

## V1 immutable outcome and V2 correction

The first immutable GPU attempt,
`cutedsl-a-d-v1/evidence/20260729T011116Z-847b30428c54`, closed before timing.
All eight `(M, tactic)` proofs independently rejected the frozen
`CUTE_DSL_ARCH=sm_100` setting: CuTe-DSL 4.5.2 requires the
architecture-qualified `sm_100a` target for `MmaF16BF16Op`/tcgen05 on B200.
V1 remains sealed as a no-replacement harness result and is never mutated or
reused.

V2 changes only the controlled architecture target to `sm_100a`, which is
also the B200 target reported by the pinned CuTe-DSL runtime. It uses a new
variant name, cache root, lease sentinel, source commit, and content-addressed
READY record; all correctness, topology, timing, cache, and promotion gates
remain unchanged.

## V2 immutable outcome and V3 topology correction

The second immutable GPU attempt,
`cutedsl-a-d-v2/evidence/20260729T011614Z-1f26ad3f6089`, compiled and cleared
the numeric/TopK gates, then closed before timing because the original leaf
contract required equal one-node event sequences. All eight proofs observed
the same production topology mismatch.

A separately leased raw-event diagnostic established the actual eager leaf
sequences:

- stock:
  `nvjet_sm100_..._splitK_...` followed by
  `cublasLt::splitKreduce_kernel`;
- candidate: one `kernel_cutlass_kernel_TgvGemmCuteExtKernel...` kernel.

The two stock nodes jointly implement the single frozen
`torch.mm(..., out_dtype=float32)` production call. Treating the split-K
reduction as an unrelated node, or requiring the candidate to retain it,
would reject the optimization mechanism and would not match the production
interface.

V3 therefore changes the topology contract to exact target-*subgraph*
substitution: stock nodes `[0,1]` must be the identifiable cuBLAS GEMM and
split-K reduction, candidate node `[0]` must be one identifiable CuTe/CUTLASS
GEMM, and every containing-region node after those prefixes must match exactly
in order and launch signature. Leaf timing still includes the whole production
call in both arms. V2 remains sealed with no timing, and V3 uses another new
variant, cache root, sentinel, commit, and READY record.

## V3 immutable outcome and V4 compiler-artifact correction

The third immutable GPU attempt,
`cutedsl-a-d-v3/evidence/20260729T012509Z-731d2aae71b6`, cleared numeric,
TopK, eager-substitution, CUDA Graph substitution, mutation, poison, and
replay checks for every `(M, tactic)` combination. It then closed before
timing because each code-generation directory contained zero MLIR, PTX, and
CUBIN files.

Source inspection identified an evidence-control namespace mismatch. The
kernel entry points use `cute.experimental.jit`, whose CuTe-DSL 4.5.2 runtime
reads `CUTE_EXPERIMENTAL_DSL_*`; V3 set artifact retention under
`CUTE_DSL_*`. V4 freezes both runtime namespaces, applies
`KEEP=ir,ptx,cubin` and the per-proof dump directory to the experimental
namespace, and closes each retained file byte-for-byte against the sole
in-memory compiled object's `__mlir__`, `__ptx__`, and `__cubin__` payloads.
If the compiler does not emit a file, the exact retained payload is exported
into the immutable proof directory; multiple compiled objects, missing
payloads, duplicates, or content mismatch fail closed.

V4 changes no production kernel, tactic, shape, baseline, workload boundary,
timing rule, or promotion threshold. V3 remains sealed as a no-replacement
harness result; V4 uses a distinct variant, cache root, sentinel, source
commit, and content-addressed READY record.

## V4 immutable outcome and V5 store-path correction

The fourth immutable GPU attempt,
`cutedsl-a-d-v4/evidence/20260729T013828Z-a4619809a572`, retained and
byte-closed one MLIR/PTX/CUBIN set for every combination. Every proof reached
the code-generation gate and confirmed SM100, one-CTA tcgen05/TMEM, TMA
loads, FP32 IR, and `st.global.b32`. It then closed before timing because the
gate also required `UTMASTG`.

That requirement contradicted the frozen kernel source and generated code.
The input path uses TMA (`cp.async.bulk.tensor` in PTX and `UTMALDG` in
SASS), while the warp-specialized epilogue is explicitly
TMEM-to-RMEM-to-GMEM through predicated direct stores (`st.global.b32` in PTX
and `STG.E` in SASS). V5 requires this exact mechanism: TMA loads, no TMA
store, and matching direct FP32 global-store evidence in IR, PTX, and SASS.

V5 changes no production kernel or measurement contract. V4 remains sealed
as a no-replacement harness result; V5 again uses a distinct variant, cache
root, sentinel, source commit, and content-addressed READY record.

## V5 final immutable outcome

The fifth immutable GPU attempt,
`cutedsl-a-d-v5/evidence/20260729T014228Z-a8181978f27b`, completed under one
B200 lease. All eight `(M, tactic)` combinations passed the adversarial
correctness, exact TopK, eager/graph substitution, graph replay, generated
code, compiler-artifact, and warm-cache gates. The cache was then frozen and
all eight stock-versus-stock identity lanes completed without claiming a
performance win. All 16 produced timing results passed independent audit.

Every candidate failed its first required leaf-eager lane, so early-stop
correctly prevented graph and containing-region timing:

| Bucket/tactic | Aggregate speedup range | Mean series median, stock/candidate |
|---|---:|---:|
| M16 A | `0.2831x–0.4024x` | `39.595/114.352 us` |
| M16 B | `0.2757x–0.3999x` | `53.504/151.909 us` |
| M16 C | `0.2706x–0.3756x` | `38.064/114.160 us` |
| M16 D | `0.2670x–0.3891x` | `48.320/147.648 us` |
| M32 A | `0.2751x–0.3784x` | `50.197/146.683 us` |
| M32 B | `0.2788x–0.3911x` | `39.205/115.141 us` |
| M32 C | `0.2715x–0.4022x` | `39.397/116.075 us` |
| M32 D | `0.2892x–0.4052x` | `39.541/114.293 us` |

The terminal decision is `no-replacement` for both M16 and M32. Production
dispatch remains off. The complete evidence directory and its compiler cache
are read-only; the cache manifest SHA-256 is
`835b1d7ba2e5af64f7de9d6d607dd075ae067633288cc69c561475b7c587093f`.
