# GLM-5.2 Task 04: attention q_b prefill two-SM result

Date: 2026-07-29

Disposition: **NO REPLACEMENT** for attention `q_b_proj` prefill at
`M=4096, N=16384, K=2048` on B200. The current-source DeepGEMM exact-M/N/K
route fails every production-active CUDA Graph performance boundary. All
three mandatory genuine CUTLASS 4.2.1 two-SM candidates are substantially
slower than stock. No refinement route is eligible, no NCU question remains,
and production stays stock/default-off.

## Exact production identity

The exact repository bases before campaign commits were:

- Kernel-Harness:
  `c153bced679f4e502792890557bfaa89ade31453`;
- SGLang:
  `7ab48410199c87abd78bc6761d495bcc835069c9`.

Two fresh scheduler-leased B200 processes reached this call chain with
`SGLANG_GLM52_OPT=0`:

`Fp8LinearMethod.apply` →
`deepgemm_w8a8_block_fp8_linear_with_fallback` →
`w8a8_block_fp8_matmul_deepgemm` →
`deep_gemm.fp8_gemm_nt`.

The operation context was `q_b_proj`, not the DSA indexer's `wq_b`.
`q_b_proj` has N16384 K2048 at local M4096; the indexer up-projection is a
different N4096 operation. Global GLM52 experiment registry counters remained
unchanged.

The observed production ABI was:

| Value | shape | dtype/layout |
|---|---|---|
| q-a RMSNorm output | `[4096,2048]` | BF16 contiguous |
| quantized activation | `[4096,2048]` | FP8 E4M3 contiguous |
| activation scale | `[4096,4]` | int32 packed UE8M0, stride `[1,4096]` |
| weight | `[16384,2048]` | FP8 E4M3 contiguous |
| weight scale | `[16384,4]` | int32 packed UE8M0, stride `[1,16384]` |
| output | `[4096,16384]` | BF16 contiguous |

The containing query-preparation boundary executes q-a RMSNorm, stock
group-128 FP8 quantization, q_b projection, the `[4096,64,256]` head view,
the 192/64 q-nope/q-pe split, and reached interleaved RoPE on the attention
stream. Its graph has four kernel nodes in that order. The A1 candidate graph
is node-for-node identical to stock except for the q_b specialization at node
2. Input-mutation replay, output-poison replay, deterministic replay,
non-default-stream execution, and forbidden-node checks all pass.

The production prefill graph backend is active, breakable, and promotional;
graph performance is therefore a required gate, not advisory.

## Stock source and binary identity

The selected stock JIT entry is
`kernel.sm100_fp8_fp4_gemm_1d1d.5555bbc002eeba36abda9214e8606d6c`.
Its current source selects:

- `compiled_dims=""`;
- tile `128x224x128`;
- stage count 6;
- 148 SMs;
- two SMs per cluster;
- no swap-AB.

The retained source SHA256 is
`03cacff2c84012db57b524ca9e5558cf1b18d884eed417f7919e73beeb37171d`;
the cubin SHA256 is
`6557d613379987792bf88d43c3a2c86f42ba60b814af576ba65a980a9d5ffda6`.
Disassembly contains 90 `UTCQMMA.2CTA` and zero `UTCQMMA.1CTA`, while the
actual graph reports cluster `2x1x1`. Both fresh processes reproduce the
source, cubin, ABI, graph signature, launch, semantic replay, and output hash.

The installed `sgl-deep-gemm==0.1.4` `_C.so` SHA256 is
`0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.

## A0 controls

Identity controls ran at leaf, SGLang apply, and containing-region boundaries
in eager and CUDA Graph modes. Every lane used three alternating AB/BA series
with 50 pairs per series. All correctness and graph-liveness checks passed,
and identity controls were forced to non-win:

| Boundary | all four-estimator values | every series >=1.03 |
|---|---:|---|
| leaf eager | 0.997900–1.014108 | no |
| leaf graph | 0.997912–1.003869 | no |
| apply eager | 0.969720–1.024124 | no |
| apply graph | 0.997700–1.001980 | no |
| region eager | 0.954281–1.037877 | no |
| region graph | 0.994218–1.004397 | no |

One earlier A0 leaf result was captured before the Task 04 canonical workload
and artifact files reached their final state. Its self-audit now detects the
hash drift. It is retained as superseded and inadmissible; the later
`a0_boundaries_20260729/leaf_eager_identity.json` is the valid replacement.

## A1: current-source DeepGEMM specialization

The bounded per-call variants were dynamic `compiled_dims=""`, compiled N/K,
and exact compiled M/N/K. They changed no DeepGEMM source, registry, scale
format, process-global SM count, PDL, or tensor-core-util setting. All selected
candidate calls were real candidate calls with zero fallback and zero
reference delegation.

Wrapper-relative leaf eager measurements appear strong:

| Variant vs stock wrapper | required estimator range | gate |
|---|---:|---|
| dynamic | 1.097233–1.156023 | pass |
| compiled N/K | 1.083087–1.160332 | pass |
| exact M/N/K | 1.084587–1.173472 | pass |

The required direct same-process controls show that compile-time
specialization itself does not supply that gain:

| Direct comparison | required estimator range | gate |
|---|---:|---|
| dynamic → N/K | 1.008233–1.023747 | fail |
| dynamic → M/N/K | 1.006812–1.021330 | fail |
| N/K → M/N/K | 0.994312–1.007594 | fail |

Device profiles for the wrapper-relative runs put both sides near 82.5–84.9
microseconds, while separately recorded direct host-submission medians are
about 42–45 microseconds. The wrapper-relative screen therefore cannot be
attributed to the `compiled_dims` mechanism. CPU submission is recorded
separately and is not used as a kernel or region win.

The exact M/N/K candidate then ran every required production boundary:

| Boundary | required estimator range | graph semantics | gate |
|---|---:|---|---|
| apply eager | 1.105531–1.129032 | n/a | pass |
| region eager | 1.070964–1.118206 | n/a | pass |
| leaf graph | 1.016756–1.023797 | pass | **fail** |
| apply graph | 1.018327–1.025796 | pass | **fail** |
| region graph | 1.012810–1.019586 | pass | **fail** |

The N/K JIT source fixes `[0,16384,2048]`; the exact source fixes
`[4096,16384,2048]`. Their cubin hashes are respectively
`241d12a6c78ff5a7fb22043953cfd5fdb30c5a3e216253efc42e9fb51ce52626`
and
`cd3348aa8e978378b666c055027d4785b3e9563aa581dd37843fb905105f9a82`.
Each contains 16 `UTCQMMA.2CTA`, zero `UTCQMMA.1CTA`, TMA load/store
instructions, no stack or local allocation, and runs in an actual `2x1x1`
cluster. The cubins contain no embedded PTX; the current DeepGEMM tcgen05
header retains the `cta_group::2` source instruction, while SASS and runtime
geometry are the authoritative lowering proof.

The diagnostic A1 Python wrapper follows the stock Python wrapper's
per-call `new_empty` output allocation pattern. CUDA event timing excludes the
host allocator path, but this does not establish the stricter installed
existing-output-buffer ABI. That is an independent non-promotion caveat in
addition to the decisive graph failures.

## B1: genuine CUTLASS 4.2.1 two-SM portfolio

The mandatory B1 implementation was built from the pinned CUTLASS 4.2.1 tree
at `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`. It directly consumes the
production packed int32 UE8M0 K128 scales in CTA/cluster scope. It performs no
external scale expansion, physical transpose, workspace conversion, helper
kernel, output copy, or global runtime mutation. Its output buffer is prepared
before timing and passed directly to the kernel.

Fresh adversarial cases covered production-quantized values, zero activation,
alternating FP8 extrema, and row/byte-varying packed scales. All three variants
were bitwise equal to stock, overwrote poisoned output, and preserved every
input and scale. Production q_b operands originate from the finite stock
quantizer; NaN/Inf injection is outside this promotional ABI and no
candidate-only nonfinite policy was invented.

All topology proofs pass:

| Variant | grid | PTX `cta_group::2` MMA | SASS `2CTA/1CTA` | registers | cluster |
|---|---:|---:|---:|---:|---:|
| direct 128x128x128 | `[32,128,1]` | 4 | 4 / 0 | 79 | `2x1x1` |
| direct 128x256x128 | `[32,64,1]` | 8 | 8 / 0 | 190 | `2x1x1` |
| transpose-equivalent 128x128x128 | `[64,64,1]` | 4 | 4 / 0 | 75 | `2x1x1` |

Each graph contains one candidate kernel node and no helper/copy node. The
retained SM100a cubin SHA256 is
`c5d6d956a4fdfbc9647850345c078a51fe9ac2c4420591204f6523ab8aa473ba`;
the importable module SHA256 is
`1a5b82e0d7d85efc50968e25a9b6d87830d12346f3b2565806a051e673e46662`.

All three 3x50 runner processes exited zero because their correctness,
accounting, and infrastructure contracts passed. That exit status is not a
performance win. Every four-estimator series failed:

| Variant | required estimator range | device-profile speedup | decision |
|---|---:|---:|---|
| direct 128x128x128 | 0.273497–0.533480 | 0.183965 | stop |
| direct 128x256x128 | 0.571031–0.815971 | 0.416843 | stop |
| transpose-equivalent 128x128x128 | 0.268189–0.310887 | 0.183982 | stop |

## Profile-gated stop

The plan admits B2 only when a correct A1/B1 candidate is within 10 percent of
stock, or a concrete profile identifies one tractable tile, stage, CLC, or
scale-producer limiter. The B1 ceiling is 0.8159706605, below the within-10
percent threshold of 0.9090909091; the single-kernel device profiles are worse.
No profiler artifact identifies a tractable limiter that could plausibly close
that gap.

Therefore:

- B1 stops after its mandatory direct and transpose-equivalent portfolio;
- zero of the two allowed refinements were spent;
- B2 is not eligible;
- NCU was not invoked because there is no concrete profiler question.

This follows the KernelWiki and CUDA/PTX/SASS workflow: topology and
instruction questions were closed with current source, PTX, cubin,
disassembly, resources, and graph geometry. NCU was not used as an unbounded
search tool.

## Dispatch, default, and rollback

An evidence-only fail-closed policy probe passed:

- default-off: zero candidate calls, one stock fallback;
- exact-armed: one exact M/N/K candidate call, zero stock calls;
- unsupported M32 metadata: fallback before candidate invocation;
- explicitly selected unsupported metadata: abort, zero stock substitution;
- injected post-selection failure: propagated, zero stock retry.

The probe also binds stock and exact-armed region graphs and proves that only
the q_b node changes. It is not installed into SGLang. Since no candidate
passes performance gates, there is no Task 04 production enable route.

The archived `q_b_prefill.py` remains inadmissible: it packs activation scales
inside the candidate call, caches or repacks weight scales outside the timed
region, uses a non-production scale adapter, mutates global SM state, and
measures a synthetic boundary. None of its historical timings were reused.

Rollback is a no-op: retain stock SGLang. The SGLang branch contains only the
no-replacement record at commit
`e32a87e1949cf38db0b4be0fa6e34779a3a8f224`; no runtime source was changed.

## Environment, acceptance, and validation

The final manifest records four B200 GPUs (CC10.0), driver 610.43.02, CUDA
compiler 13.2.78, PyTorch 2.11.0+cu130, Triton 3.6.0, NCU 2026.1.1, Nsys
2025.6.3, Ninja 1.11.1, and CMake 3.31.10. Root free space was
46,362,857,472 bytes, safely above the 8 GiB stop threshold. All CUDA work ran
through the flexible-GPU scheduler wrapper with Task 04-local DeepGEMM,
Triton, CUDA, and extension caches.

Only four GPUs and GLM-5.2 configuration files are present; no checkpoint
weight shards or TP8 lane exists. This does not create an external-acceptance
candidate because required local graph and leaf gates already fail.

Validation closes as follows:

- 32 targeted unit tests pass;
- serving-native selftest: 43 fixed workloads, pass;
- testbench selftest: 24 tasks, zero problems;
- full `verify_harness.py --json` under the scheduler wrapper: pass;
- 17 citable serving-native schema-v2 results: all valid;
- one early superseded result: retained, marked inadmissible, not cited;
- A1 terminal audit, B1 terminal audit, dispatch probe, topology audit,
  correctness probe, and final manifest: pass;
- knowledge lint: 14 entries, zero problems; indexes and distillation current;
- Python compilation, shell syntax, and scoped whitespace checks: pass.
