# index_score_prefill_ptx_r1 — CPU audit, ABI lock, inherited negatives

All of this is GPU-free. No installed package, historical worktree, or sibling
worktree was modified.

## 1. Environment / provenance

| Item | Value |
|---|---|
| python | 3.12.13, `/home/qinhaiyan/miniconda3/envs/sglang/bin/python` |
| live `deep_gemm` | `…/envs/sglang/lib/python3.12/site-packages/deep_gemm`, VERSION **0.1.4** |
| nvcc | 13.2 V13.2.78 → JIT arch string `sm_100f` (`get_arch(false, true)`) |
| worktrees | `worktrees/index-score-prefill/{deepgemm,sglang,kernel-harness}` @ `goal/glm52-hotspot-index-score-prefill` |
| caches | `cache/index_score_prefill_ptx_r1/{deepgemm,triton,torch_extensions,cuda,xdg,build}` (all task-local, exported) |
| free disk | 9.4 GiB at start → 8.2 GiB after building the JIT roots (threshold ≥8 GiB) |

**Install-path trap, resolved.** A second `sgl_deep_gemm` tree exists at
`/mnt/OS-oKqEXySb/home/qinhaiyan/.local/lib/python3.12/site-packages/deep_gemm`.
It is **not** on this interpreter's `sys.path` — `import deep_gemm` resolves to
the conda site-packages copy. Every parity claim below is against the conda copy,
i.e. against what production actually compiles.

## 2. Source parity — the target file is untouched

```
sha256  240625ff2979a7356c3d4be772d0c3670410be4c36a63df8c8d34221ed45a1ec
  …/site-packages/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh
  …/worktrees/index-score-prefill/deepgemm/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh
```

Byte-identical. The rest of the worktree's include tree has drift inherited from
the MoE-W2 lineage (`comm/barrier.cuh`, `epilogue/sm100_store_cd_swap_ab.cuh`,
`impls/sm100_fp8_fp4_gemm_1d1d.cuh`, `impls/sm90_fp8_gemm_1d1d.cuh`,
`impls/sm90_fp8_mega_moe.cuh`, plus an extra `impls/sm90_mega_moe_pre_dispatch.cuh`).
**None of those are in `sm100_mqa_logits.cuh`'s include closure**, but to remove
the question entirely both A/B include roots are built from the *installed*
headers, never from the worktree (`glm52_index_score_prefill/dg_include_tree.py`,
which asserts file-by-file that the stock root is pristine and that an identity
root differs in exactly one path).

## 3. Frozen ABI — the production prefill call

`sglang/…/attention/dsa/dsa_indexer.py:1194-1232`, `Indexer._get_topk_ragged`:

```python
q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8[:q_offset], weights[:q_offset])
logits = deep_gemm.fp8_mqa_logits(q_padded, kv_fp8, w_padded, ks, ke, clean_logits=False)
```

| Arg | Shape | Dtype / layout |
|---|---|---|
| `q` | `[M, 32, 128]` | `float8_e4m3fn`, contiguous |
| `kv` | `([N,128], [N])` | `float8_e4m3fn` / `float32`, both contiguous |
| `weights` | `[M, 32]` | `float32`, `stride(1)==1`; carries the per-token q-scale **and** `softmax_scale = 128**-0.5` folded in |
| `ks`, `ke` | `[M]` | `int32`, contiguous |
| `clean_logits` | `False` | out-of-`[ks,ke)` logits are **don't-care** |
| out | `[M, N]` view of `[align(M,4), align(N+256,256)]` | `float32`, `stride(0) != N` |

`_pad_heads_for_deep_gemm` is a no-op at GLM-5.2's `index_n_heads = 32`.
`index_head_dim = 128`, `index_topk = 2048`, page size 64.

`clean_logits=False` is load-bearing: the downstream
`fast_topk_transform_ragged_fused` re-masks by `(row_starts=ks, lengths=ke-ks)`,
so the `-inf` pre-fill is skipped. **A replacement must therefore be bit-exact
inside `[ks[m], ke[m])` and is free outside it** — comparing the full buffer
would fail a correct identity. The probe hashes only the in-range region.

Instantiated template for this shape (read out of the JIT cache and reproduced
in the CPU compile):

```
deep_gemm::sm100_mqa_logits<false, 32, 128, false, 4, 256, 3, 5, 148, 128, 256, float, float>
   kIsFP4=false  kNumHeads=32  kHeadDim=128  kIsCompressedLogits=false
   BLOCK_Q=4  SPLIT_KV=256  kNumQStages=3  kNumKVStages=5  kNumSMs=148
   128 specialized + 256 math threads, float logits, float reduce
```
⇒ `UMMA_M=128` (KV tokens) × `UMMA_N = BLOCK_Q*32 = 128` (q·head slots) × `UMMA_K=32`,
`kNumTmemStages=3`, 12 warps/CTA (8 math + 4 specialized), smem 221,696 B, 1 CTA/SM.

## 4. Locked workload — "M4096 balanced"

From goal-17's `serving_native/workloads.py:71-95`, described there as the
"Official balanced TP8/DP8 prefill lane":

| | |
|---|---|
| requests | 8 |
| `extend_lens` | `[512] * 8` |
| `seq_lens` | `[8192] * 8` |
| M (query rows) | **4096** |
| N (ragged KV) | **65536** |
| `ks`/`ke` | per request `ks = k_off`, `ke = k_off + arange(seq-extend+1, seq+1)` |
| logits | ~1.07 GiB, single unchunked call (below the B200 3,063,848,894-byte guard) |

## 5. Inherited negative evidence (must not be re-litigated)

**goal-17 `17-indexer_score_prefill` — no-replacement.** Four attempts, all
**host-side chunk-scheduling / launch-shape policy**; no CuTe-DSL, no PTX, no
DeepGEMM fork. Broad equal-chunk balancing: score-only paired p50
0.99666× (m4096), 0.96917× (c256), 1.04642× (mixed); the mixed gain is a
scheduling artefact of nonuniform ranges (MQA launches 212.6+180.4 µs at
3169+927 rows → 88.4+221.2 µs at 2048+2048), and it **dies in every containing
region** (complete indexer 1.00395×, PCG/BCG graph split 0.99829×, +TRT-LLM DSA
1.00773×). The broad candidate additionally **failed correctness at TP4**
(rank 1 top-k mismatch in all three series).

**goal-16 `16-indexer_score_decode` — no-replacement.** Swapped the *decode*
paged backend to SGLang's shipped CuTe-DSL. Graph 1.003–1.041×, **eager a stable
0.78–0.82× regression** from dispatch alone. Bottleneck recorded as
occupancy/latency, not a roof.

**Both runs explicitly declined PTX for the same reason, and it was a tooling
blocker, not a physics one:**

> "Decline a library fork. … **The installed cubin also lacks line information,
> so inventing a source edit would not satisfy the source-evidence rule.**"

> "source counters map only to `?:0`. Register, spill, instruction-pipe, and
> stall metrics **do not support a line-specific PTX/SASS rewrite hypothesis**."

That blocker does not survive this round: DeepGEMM **JIT-compiles this kernel
from headers at run time**, and the compiler honours `DG_JIT_WITH_LINEINFO`,
`DG_JIT_DUMP_PTX`, `DG_JIT_DUMP_SASS`, `DG_JIT_PTXAS_VERBOSE`
(`csrc/jit/compiler.hpp:55-61,116-127`). The same fact means the kernel can be
changed **without patching the installed package**: `deep_gemm._C.init(root,
cuda_home)` is re-exported to Python (`deep_gemm/__init__.py:423`) and resets
`Compiler::library_include_path = root/"include"`.

## 6. Prior NCU numbers for the leaf being attacked (goal-17, same kernel)

Main 4096-row prefill launch, grid 148 × block 384, **168 reg**, 221,696 B smem,
1.0 waves/SM, occupancy limited by registers **and** shared memory, zero local ld/st:

| metric | value |
|---|---|
| duration | **114.016 µs** |
| SM throughput | 66.10 % |
| tensor-pipe active | **53.94 %** |
| `inst_executed_pipe_fma` | 34.36 % of peak-active |
| issue_active | 52.27 % |
| DRAM read | 26.01 MB @ 228 GB/s (**2.97 % of peak**) |
| DRAM write | 75.44 MB (8.63 % of peak) |
| active warps | 16.47 % (12 of 64 warps resident — by design) |
| eligible warps/cycle | **0.770** |
| top stalls / issue-active | long_scoreboard **1.127**, wait **1.164** |

Not HBM-bound, not spilling, and **neither pipe is at its roof**.

## 7. Roofline of the leaf at the locked fixture (arithmetic, pre-measurement)

Per `(q-block, kv-split)` unit — 4 q tokens × 256 KV columns = 1024 output logits:

* **Tensor**: 2 UMMAs of 128×128×128 ⇒ 4.19e6 MAC. At B200 FP8 dense
  (4.5 PFLOP/s ÷ 148 SM ÷ 1.9 GHz ÷ 2) ≈ 8000 MAC/cycle/SM ⇒ **≈ 524 cycles**.
* **FP32 epilogue**: each of 256 math threads does, per q token, 16 `FADD2`
  (the `x+|x|` ReLU) + 16 `FFMA2` (weighted accumulate) ⇒ 8 warps × 4 tokens ×
  32 packed instructions = 1056 warp-instructions, each consuming 64 of the SM's
  128 FP32 lanes ⇒ **≈ 528 cycles**.
* **Measured**: 114.016 µs × 1.9 GHz ÷ (32768 units ÷ 148 SM) ⇒ **≈ 978 cycles/unit**.

524 + 528 = 1052 ≈ 978. **The tensor pipe and the FP32 epilogue are running
essentially serialized, each at roughly half duty.** That is consistent with
every NCU number above (tensor 53.94 %, fma 34.36 %, issue 52.27 %) and it is
the only sizeable headroom in this kernel: perfect overlap would be ≈1.85×.

This is a *different* claim from "the kernel is compute-bound" and it is what
makes a PTX/SASS identity worth attempting here, where goal-13's tensor-pipe-
bound prefill `o_proj` (91.28 % tensor pipe) correctly was not.

## 8. Why the region gate is the hard one

goal-17 Nsys, unchunked m4096 score range (`_get_topk_ragged`), one invocation:

| kernel | µs | share |
|---|---:|---:|
| PAGED top-k transform | 175.872 | **58.8 %** |
| `sm100_mqa_logits` | 111.840 | 37.4 % |
| K+scale Triton gather | 5.632 | 1.9 % |

With the leaf at 37.4 % of the region, a region ratio of 1.03 needs a **leaf
ratio ≈ 1.085**; 1.10 leaf ⇒ ≈1.036 region. Anything below ~1.09 leaf cannot
clear the plan's containing-region floor, so that is the real bar.

## 9. Two facts that change the integration shape

**(a) Prefill MQA is never inside a captured CUDA graph.** `_get_topk_ragged`
is reached either eagerly, or through `pcg_dsa_indexer_prefill_split` /
`bcg_dsa_indexer_prefill_split`, which are `@register_split_op()` — a declared
graph break that runs the body eagerly on every replay. A `graph_only` KernelSpec
keyed on `torch.cuda.is_current_stream_capturing()` (as o_proj/W2 use) would
therefore **never select here**. The plan's "graph-only OK" is an allowance, not
a requirement, and it is moot: this candidate is a DeepGEMM *device-source*
identity behind the unchanged `deep_gemm.fp8_mqa_logits` call, so it carries
**no Python provider tax in either mode** — which is precisely the tax that
forced graph-only on the decode GEMM tasks. Both eager and graph-replay leaf are
measured anyway.

**(b) A fail-open trap in DeepGEMM's JIT.** `LaunchRuntime::generate`
(`csrc/jit/kernel_runtime.hpp:123-126`) memoises the include hash in a
**process-static**:

```cpp
static std::string include_hash;
if (include_hash.empty())
    include_hash = include_parser->get_hash_value(code);
```

So calling `_C.init` with a second include root *inside one process* leaves the
cache key unchanged and the first arm's cubin is silently reused — an A/B that
would report "candidate == stock" while never having run the candidate. The
probe therefore uses **one worker process per arm** (all inside one lease, one
GPU) and every arm proves its binary: the SASS of the cubin the JIT produced is
compared instruction-for-instruction against the CPU-compiled reference for that
arm, and a mismatch aborts instead of reporting a number.

## 10. Identities built (≤2) + one diagnostic

Generated from the installed header by exact-match replacement
(`glm52_index_score_prefill/make_variants.py`, which pins the stock sha256 and
fails if the anchor is not found exactly once), so the diff is the whole spec.

| name | change | diff lines |
|---|---|---:|
| `infini_kernel_glm52_index_score_prefill_mqa_v1` | `kNumHeads==32`: issue both TMEM half-loads then **one** `tcgen05.wait::ld`, as the `kNumHeads==16` branch already does (stock waits after each half) | 12 |
| `infini_kernel_glm52_index_score_prefill_mqa_v2` | `kNumHeads==32`: stage `BLOCK_Q` tokens two at a time — 4 TMEM half-loads behind one wait, stage released after the final pair's loads | 84 |
| `diagnostic_noreduce` (**never promotable**) | deletes the 32-head ReLU+weight reduction, keeps every TMEM value live via a zero-instruction `asm`; numerically wrong on purpose, measures the UMMA+TMEM+store floor | 30 |

Both identities keep every load, every destination register, the per-token
reduction and the store order unchanged ⇒ bit-exact by construction.

## 11. CPU-only generated-binary evidence (no GPU lease spent)

`nvcc 13.2 -cubin --gpu-architecture=sm_100f` with DeepGEMM's exact JIT flags,
on the exact production instantiation:

| arm | entry symbol | registers | spills | stack | barriers | SASS instrs |
|---|---|---:|---:|---:|---:|---:|
| stock | `_ZN9deep_gemm16sm100_mqa_logitsILb0ELj32E…` | 168 | 0 | 0 | 9 | 960 |
| v1 | identical | 168 | 0 | 0 | 9 | 952 |
| v2 | identical | 168 | 0 | 0 | 9 | 984 |
| diag_noreduce | identical | 168 | 0 | 0 | 9 | 904 |

168 registers reproduces goal-17's NCU reading exactly, and is the ceiling
`__launch_bounds__(384, 1)` implies (65536 / 384 → 168). **v2's extra 32-register
staging bank costs nothing and does not spill.**

**A negative result already visible in the SASS, before any GPU time.** ptxas
software-pipelines the epilogue on its own: the eight `LDTM.x16` are hoisted and
interleaved into the `FADD2`/`FFMA2` stream (e.g. `LDTM.x16 R4, tmem[UR6+0x30]`
is issued between two `FADD2`s of the *previous* token), and the
`fence_view_async_tmem_load()` lowers to scoreboard waits on the consuming
instruction rather than a standalone barrier. Consequently **v1 changes nothing
but the removal of 8 `NOP`s** — `LDTM` 8, `FADD2` 68, `FFMA2` 64, `SYNCS.*`
counts are identical across stock/v1/v2. v1 is therefore expected to be
device-neutral; it is measured anyway rather than assumed.

The same SASS explains *why* the pipes serialize: because ptxas sinks the loads
into the arithmetic, the last `LDTM` lands ~84 % of the way through the
epilogue, and `empty_tmem_barriers[stage].arrive()` cannot fire until after it.
With only `kNumTmemStages = 3` against 2 math warpgroups there is exactly one
spare stage, so the MMA warp is blocked for most of each epilogue. v2 attacks
exactly that by pulling the release earlier.
