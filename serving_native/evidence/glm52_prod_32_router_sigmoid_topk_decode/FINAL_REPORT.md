# Task 32 final report: no replacement

Task 32 tested five bounded replacements for the active GLM-5.2 decode
sigmoid/no-aux TopK route at `M=16` and `M=32`, with FP32 logits
`[M,256]`, FP32 correction bias `[256]`, `K=8`, one group, exact ordered
int32 IDs, and bit-exact FP32 normalized weights.

The current SGLang denominator is
`sglang.srt.layers.moe.topk.biased_grouped_topk_gpu` falling through to the
unified Triton `_router_triton_kernel`. FlashInfer is installed but is not
eligible because `topk_group * num_expert_group = 1 < topk_routed = 8`.
The stock Triton launch is one warp and one row per CTA, with `BLOCK_N=256`,
`BLOCK_K=8`, grid `M`, and PDL enabled on B200.

## Correctness

T1, T2, and T3 passed the serving-native exact checks. The native CUDA C1 and
C2 implementations additionally passed a correctness-only B200 matrix covering
both token buckets and random, all-tie, and NaN/Inf inputs. All 12 CUDA cases
matched stock IDs and FP32 weight bits exactly. This probe collected no timing
samples:

- `cuda_c1_c2_correctness_v1.json`
- SHA-256 `81df376bdc71d755fd5ed981699b747f879ba1d769e11b323936fd169819a6fa`

The native CUDA implementation reproduces the stock sigmoid instruction
sequence, bias-only ranking, finite-floor NaN ranking, low-ID tie behavior,
selected-value reduction tree, full-precision division, output ownership, and
PDL placement. TVM-FFI's portable `sm_100` NVCC target cannot assemble
Triton's `sm_100a` `redux.sync.max.f32`, so C1/C2 use an exact shuffle/max
butterfly after ranking NaNs have been removed.

## Performance result

Every result below contains three independent same-process AB/BA series, ten
complete ordered pairs per series, exact pre/post correctness, raw samples,
hardware/source provenance, and an independent valid audit. A lane passes only
when pooled, order-balanced, AB-median, and BA-median estimates all reach
`1.03x` in every series.

| Candidate and first decisive lane | Pooled | Order balanced | AB median | BA median | Result |
|---|---:|---:|---:|---:|---|
| T1 M16 eager | 0.957706x | 0.966851x | 0.952564x | 0.981352x | fail |
| T2 M16 eager | 0.985040x | 0.976637x | 0.976545x | 0.976730x | fail |
| T3 M16 eager | 1.016984x | 0.996997x | 0.985393x | 1.008739x | fail |
| C1 M16 eager | 1.617345x | 1.670033x | 1.540275x | 1.810722x | pass |
| C1 M32 eager | 1.703614x | 1.735348x | 1.608974x | 1.871647x | pass |
| C1 M16 CUDA Graph | 1.020450x | 0.980981x | 0.991111x | 0.970954x | fail |
| C2 M16 eager | 1.681270x | 1.742136x | 1.558121x | 1.947883x | pass |
| C2 M32 eager | 1.696706x | 1.701244x | 1.533333x | 1.887541x | pass |
| C2 M16 CUDA Graph | 0.872381x | 0.898709x | 0.912863x | 0.884774x | fail |

The eager C1/C2 gains are dispatch-path effects, not faster device kernels.
The raw eager profiler records C1 at 3.329 us and C2 at 3.552 us versus the
stock Triton kernel at 2.655 us and 2.656 us respectively. CUDA Graph removes
the host-dispatch gap and both native variants lose, while exact graph replay,
stable pointers, input mutation, output poisoning, and graph correctness all
pass.

Per the early-stop contract, T1--T3 did not advance beyond their losing M16
eager lane. C1/C2 advanced through M32 eager and then stopped at the first
required losing CUDA Graph lane. Containing-region and topology measurements
cannot promote a leaf that fails the mandatory graph lane and were therefore
not run.

## Disposition

The terminal decision is `no-replacement` for both M16 and M32. No Task 32
candidate is wired into production dispatch, and the current unified Triton
kernel remains the default and only production route.

The frozen source revisions used by the final replay are Kernel-Harness
`967a2b97ba37a6ebe005b5015286ec47d63f000b` and SGLang
`9fdb9c7f7e1261302ff0642740a9b15c859674ee`. The final stock reachability
probe SHA-256 is
`e61f6d338d6e8f61adbfd75456e75d025f0626febefb8ba3c31c4de1bfb865d1`.

The next justified device-code direction is an `sm_100a` implementation that
retains Triton's hardware FP32 redux instruction or a Triton transformation
that reduces the eight ordered selection passes without changing exact stock
semantics. CUTLASS, tcgen05, TMEM, and DeepGEMM tuning remain inapplicable to
this standalone non-GEMM leaf.
