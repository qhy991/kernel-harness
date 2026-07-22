# Static reachability and production contract

This is CPU-only source evidence captured from the isolated goal-06 worktrees.
The locked campaign records the exact worktree commits and runtime binary
identity next to every measurement.

## GLM-5.2 call path

`GlmMoeDsaForCausalLM` inherits `DeepseekV2ForCausalLM` at
`sglang/python/sglang/srt/models/glm4_moe.py:1466`. The DeepGEMM MoE runner's
`_run_masked_gemm` implementation at
`sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:373-572` executes:

1. masked grouped W13 into a newly allocated BF16 `gateup_output`;
2. `_varlen_deep_gemm_silu_mul_quant` on that output;
3. MXFP8-only rescue scale packing when applicable (not ordinary GLM block FP8);
4. allocation of a BF16 `down_output`;
5. masked grouped W2 through
   `sglang.srt.layers.deep_gemm_wrapper.entrypoint.grouped_gemm_nt_f8f8bf16_masked`;
6. optional propagation of the overlap return `(block_m, threshold)` into the
   meta-overlap state.

The production region surrounding this compute path is DeepEP
`dispatch -> W13 -> SwiGLU+quant -> W2 -> combine`. Isolated W2 timing is useful
only for decomposition; it cannot establish a region or end-to-end win.

## Fixed W2 decode shapes and current-source headroom

The plan-fixed EP8 shape reproduced by the original single-GPU component and
handoff catalogue has 32 local experts and a fixed 1024-row expert slab. For
local M16, it sets `expected_m=4` with 128 valid top-k assignments; for local
M32 it sets `expected_m=8` with 256 assignments. W2 is K=2048, N=6144 with
128-column scale groups. Those single-GPU tasks are labelled
`single_gpu_plan_catalog_*_not_current_sglang`; they are not current-source
evidence and do not prove that eight ranks communicate or replay a server graph.

Current SGLang source has an important, separately preserved drift from that
catalogue. `_DeepEPDispatcherImplLowLatency.dispatch_a` computes
`(M * EP * topk + num_experts) // num_experts`. At exactly divisible EP8 M16
and M32 this selects `expected_m=5` and `9`; this is observed current-source
behavior and its intent is unknown. The harness keeps the plan's 4/8 names and
adds explicit `*_current_source_m5`/`*_current_source_m9` workloads. Static
source establishes 5/9 as the checkout's source-derived behavior, not as a
deployed-runtime fact. An EP8 runtime trace is still required before calling it
production evidence; the
plan-only 4/8 probes are never relabelled current-SGLang evidence.

The available communication topology is EP4. It has 64 local experts and the
same source formula selects one-row-headroom `expected_m=3/5`. It is
labelled `diagnostic_ep4_not_production` in the serving-native result. Its
M16/M32 dispatch/combine observations may identify a floor or a regression, but
they may never enable an EP8 production bucket.

The explicit `ep4_deepep_ll_moe_region_decode_m16/m32` workloads join raw
low-latency dispatch, packed W13, fused activation/quant, packed W2, and raw
low-latency combine in one lower-level eager callable. They hard-code no overlap
or recipes and do not exercise `DeepEPDispatcher` split phases or the server
graph adapter. They preserve EP4's 64-expert/512-row shape and current-source
`expected_m=3/5`, but remain non-promotable diagnostics.

## Packed int32 UE8M0 handoff

On supported Blackwell systems, `DEEPGEMM_SCALE_UE8M0` is true
(`deep_gemm_wrapper/configurer.py:37-39`) and JIT EP activation defaults on
(`sglang/srt/environ.py`, `SGLANG_OPT_USE_JIT_EP_ACTIVATION`). In the applicable
W2 path, `_varlen_deep_gemm_silu_mul_quant` allocates:

- FP8 data shaped `(E, slab, 2048)`; and
- packed scale storage shaped `(E, 4, slab)` with dtype `int32`, because
  `G=2048/128=16` and four UE8M0 groups occupy each int32.

The fused activation kernel writes that packed storage directly and the helper
returns its transpose, logically `(E, slab, 4)`. See
`deep_gemm.py:993-1025`. The following W2 path calls a separate layout pack only
inside its `use_mxfp8` branch when the scale is not already `int32`
(`deep_gemm.py:517-528`). Ordinary GLM block FP8 never takes that rescue branch.
The harness therefore fails closed unless the fused handoff already returns the
exact packed ABI; it never times a synthetic scale adapter.

The serving-native probe enforces the exact grouped MN-major layout, not dtype
alone: W2 activation scales are `(E, slab, 4)` with stride
`(slab*4, 1, slab)`, W2 weight scales are `(E, 6144, 4)` with stride
`(24576, 1, 6144)`, and EP4 W13 dispatch scales are `(64, 512, 12)` with stride
`(6144, 1, 512)`. These metadata checks occur during setup or untimed
correctness projection, never via a timed host read.

Allocation remains in the production callable: the FP8 activation and packed
scale buffers are allocated inside the fused activation helper, and W2 allocates
`down_output` at `deep_gemm.py:534-536`. Whether allocator calls, Python dispatch,
or device launch gaps dominate M16/M32 is a measurement question for the handoff
workload and Nsight Systems, not a static conclusion.

## Wrapper, recipes, overlap, and return value

The SGLang grouped masked wrapper accepts `overlap_args`, `max_block_n`,
`recipe_a`, and `recipe_b`. The production runner records the overlap start
event, chooses `max_block_n`, passes the recipes and overlap fields, and consumes
the optional overlap return. A valid replacement must preserve every one of
those semantics even if a particular measured recipe resolves them to `None`.

Current `SboFlags.enable_combine_down_gemm_two_stream_overlap()` excludes the
DeepGEMM branch on Blackwell, so source predicts no active down-GEMM overlap on
this B200 checkout. That does not turn the EP4 composition into overlap proof:
it hard-codes `None` instead of tracing the production server's resolved state.
The wrapper and fallback must continue to preserve overlap/signal/return
semantics if backend selection or flags change.

The current GLM-5.2 registry path is deliberately fail-closed. In
`deep_gemm_wrapper/entrypoint.py:26-99`, it dispatches the experimental MoE
candidate only when overlap and both recipes are absent. Otherwise it invokes
stock DeepGEMM, forwards recipe keywords, and, when active, forwards
`enable_overlap`, `max_block_n`, and the signal. This stock fallback must remain
active for any unproved ABI, shape, graph, or topology.

Production initialization enables PDL by default when supported:
`update_deep_gemm_config` calls `deep_gemm.set_pdl(True)` at
`entrypoint.py:248-254`, and `SGLANG_DEEPGEMM_PDL` defaults true. PDL-off can be
an ablation, but turning on the already-default production setting is not a
deployable optimization.

## Installed DeepGEMM overlap ABI caveat

The repo-local environment's installed `deep_gemm/__init__.py:235-239` exposes
`fp8_m_grouped_gemm_nt_masked` with recipe, compiled-dimension, and
`disable_ue8m0_cast` arguments, but it does not expose `enable_overlap`,
`max_block_n`, or `signal`. The SGLang wrapper has the richer call site for an
active overlap object. Thus this local wheel can validate the no-overlap W2 ABI,
but it cannot validate the active overlap ABI by pretending those keywords are
supported. Active-overlap acceptance remains blocked on a matching runtime and
the production eight-rank lane; the correct local policy is stock fallback, not
silently dropping the arguments.

## Graph and acceptance boundary

The handoff workload must include fused SwiGLU+quant allocation/launch and the
W2 output allocation/launch in its timed callable. Component tasks quantify
W13, activation, and W2 separately. The full acceptance gate additionally
requires exact DeepEP handles/signals/streams, repeated CUDA-graph replay, the
complete five-stage region, and an eight-rank server end-to-end result. None of
those requirements can be weakened or relabelled because this host has four
GPUs.
