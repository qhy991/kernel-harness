# Fused W13 reachability

## Disposition of the plan's masked-entry premise

The plan named `grouped_gemm_nt_f8f8bf16_masked` as the current normal-DeepEP
prefill entry. That premise is stale in SGLang commit
`7f0365a457379b8f6d435f55fcd6d16b817f733a`. The current reachable chain is:

1. `DeepEPMode.AUTO.resolve(is_extend_in_batch=True)` selects normal DeepEP.
2. Normal dispatch returns a flat receive buffer and per-expert token counts.
3. `pre_permute_deepep_normal_to_deep_gemm` invokes `ep_scatter`, producing a
   flat, 128-row-aligned expert-major activation, packed column-major int32
   UE8M0 activation scales, an int32 row-to-expert `m_indices`, and
   `use_masked_gemm=False`.
4. `DeepGemmMoeRunner._run_contiguous_gemm` invokes the fused-W13
   `grouped_gemm_nt_f8f8bf16_contig` call with one N=4096 output. It does not
   split the gate and up halves.
5. The masked entry remains reachable for standard/low-latency layouts, not the
   requested normal-DeepEP prefill path.

The code mapping is in:

- `python/sglang/srt/layers/moe/utils.py`
- `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py`
- `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py`

The benchmark reference deliberately calls the contiguous production wrapper
with `SGLANG_GLM52_OPT=0`. Optimizing a synthetic masked slab would violate the
outcome hierarchy in `COMMON_RULES.md`, so this goal pivots to the reachable
contiguous call while preserving the requested fused W13 mathematics.

## Frozen component ABI

- Local component process: one B200, eager CUDA-event timing.
- Production topology metadata: TP8/DP8/EP8; component evidence is not
  distributed evidence.
- Experts: 32 local of 256 total.
- Matrix family: fused W13, K=6144, N=4096.
- Replay rank: EP rank 5, selected as the largest aligned total.
- Rows: 32,982 valid; 35,200 after per-expert 128-row alignment.
- A: FP8 E4M3 `[35200, 6144]`, contiguous.
- A scale: packed int32 UE8M0 `[35200, 12]`, stride `(1, 35200)`.
- B: FP8 E4M3 `[32, 4096, 6144]`, contiguous.
- B scale: packed int32 UE8M0 `[32, 4096, 12]`, stride
  `(49152, 1, 4096)`.
- Row map: int32 `[35200]`.
- Output: BF16 `[35200, 4096]`, contiguous.
- Recipes: `None`, matching the current normal DeepEP runner.
- PDL: enabled, matching `ModelRunner` production setup.

Correctness covers every valid row passed to the following SwiGLU+quant stage.
Aligned output gaps are excluded because the consumer uses the per-expert raw
lengths. Every timed call receives a NaN-poisoned output buffer.

## Runtime-proof status

Static reachability, the single-B200 production-ABI CUDA smoke, and the
stock-E1/PSUM-E5 kernel-name trace are proven. The trace contains exactly five
matching launches of each specialization and resolves line-info source/SASS.
Three EP4 stock identity controls each for normal dispatch and combine also
pass complete-result correctness.

A live checkpoint-derived TP8/EP8 routing capture, production CUDA Graph and
overlap behavior, and the full eight-rank containing region remain runtime
gates. The only local checkpoint discovered is `GLM-5.2-NVFP4`; it is not a
valid substitute for the target FP8 packed-scale ABI. The four-GPU lane is
diagnostic only.
