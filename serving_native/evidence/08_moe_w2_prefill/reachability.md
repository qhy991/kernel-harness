# W2 prefill reachability

Date: 2026-07-22  
Kernel-Harness base: `bcd005409e65786af82c86f621507ebef12b2766`  
SGLang base: `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`

## Source-locked path

The plan's masked W2 entry is not reached by current normal DeepEP prefill.
Current source resolves the path as follows:

1. `DeepEPMode.AUTO.resolve(is_extend_in_batch=True)` returns `NORMAL` in
   `python/sglang/srt/layers/moe/utils.py`.
2. Normal dispatch returns `DeepEPNormalDispatchOutput`, including a flat
   receive tensor, optional packed scale, routing data, and the Python
   `num_recv_tokens_per_expert` list. It has no `masked_m` or `expected_m`.
3. `pre_permute_deepep_normal_to_deep_gemm` in
   `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py` calls `ep_scatter`,
   constructs flat expert-major data and `int32 m_indices`, and explicitly sets
   `use_masked_gemm=False`.
4. `DeepGemmRunnerCore.run` selects `_run_contiguous_gemm`. W13 and W2 both
   call `grouped_gemm_nt_f8f8bf16_contig`; W2 is the call around lines 289-304.
5. `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py` forwards that
   call to `deep_gemm.m_grouped_fp8_gemm_nt_contiguous`.
6. `ep_gather` consumes only routed rows from W2 output, then normal DeepEP
   combine runs.

The plan's `_varlen_deep_gemm_silu_mul_quant` and masked grouped W2 path is
selected for `DeepEPLLDispatchOutput`, which is low-latency decode rather than
normal prefill. Per the common reachability rule, this goal pivots to the
contiguous callable while retaining its W2/prefill scope.

## Streams, graph, and overlap

- Normal DeepEP dispatch/combine can allocate on communication streams and
  return completion wrappers. Whether the current stream waits is conditional
  on `async_finish`: the successful EP4 synchronous diagnostic used
  `async_finish=False`, returned a wrapper with no inner event, and required no
  wait. The exact asynchronous production overlap policy still needs a live
  deployment trace.
- The W2 wrapper itself has no signal, overlap argument, or alternate-stream
  return contract.
- `enable_two_batch_overlap` defaults false. When explicitly enabled, SGLang
  may cap DeepGEMM SMs to reserve normal-DeepEP resources; that resolved launch
  value still requires a live server capture.
- MoE A2A disables the default breakable prefill CUDA-graph path in current
  server-argument resolution. The standalone workload is therefore eager, but
  a production launch trace is still required before final graph claims.

## Best live capture points

- normal receive ABI/counts: `token_dispatcher/deepep.py` dispatch core;
- aligned scatter, `m_indices`, and final `expert_start_loc`:
  `moe_runner/deep_gemm.py` normal pre-permute plus `ep_moe_kernels.py`;
- W2 tensors/recipes/stream: `_run_contiguous_gemm` immediately before W2;
- PDL/SM/tensor-core controls: contiguous DeepGEMM wrapper;
- combine event/config: normal combine path.

The exact contiguous W2 symbol and packed ABI launched successfully in the
single-B200 component campaign. A pinned stock DeepEP overlay also launched
normal dispatch/combine successfully in a separate EP4 synchronous eager
diagnostic. The target checkpoint is not present and neither run traversed the
live EP8 W13 -> SwiGLU+quant -> W2 -> combine region. Consequently this remains
source plus component/EP4 reachability evidence, not a live TP8/DP8/EP8 trace.
