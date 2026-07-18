# Prior Art & Direction Ranking — o_proj decode 35% HBM

Retrieval sources for this campaign (primary sources — the actual production code paths —
plus the Harness's own frozen documentation and NCU methodology).

## Existence proof (from the Harness itself)
`testbench/harness/glm52_ops.py::BASELINE_CAVEAT` states, for this exact op and protocol:
> production 33.1us vs this reference 53.3us at M=16 — production is ~1.6x FASTER … only the
> scale representation differs (int32-packed ue8m0 vs float32).

33.1us at M=16 = ~38% HBM ⇒ **≥35% is reachable, and the mechanism is the packed-UE8M0 scale
representation**, not a new algorithm. This is the anchor the whole plan is built on.

## Production dispatch (SGLang, traced in the installed venv)
- `sglang/srt/layers/quantization/fp8_utils.py::deepgemm_w8a8_block_fp8_linear_with_fallback`
  quantizes activations with `scale_ue8m0=True, column_major_scales=True, scale_tma_aligned=True`
  and hands DeepGEMM **int32-packed UE8M0** scales, then calls `w8a8_block_fp8_matmul_deepgemm`.
- `fp8_kernel.py::deep_gemm_fp8_fp8_bf16_nt` → `deep_gemm_wrapper.gemm_nt_f8f8bf16` →
  **`deep_gemm.fp8_gemm_nt((A,As),(B,Bs),C)`** — the *same* entrypoint the reference uses; only
  As/Bs are packed int32 instead of float32.
- `fp8_utils.py::transform_scale_ue8m0(sf, mn)` is the weight-scale packer: it **expands** the
  block scale to per-row (`sf.index_select(-2, arange(mn)//128)`) then
  `get_mn_major_tma_aligned_packed_ue8m0_tensor`. The activation scale is packed directly (no
  expand). `configurer.py`: `DEEPGEMM_SCALE_UE8M0 = is_sm100_supported()` = True on B200.
- This is exactly what `candidate/scale_pack.cu` reproduces per-call and losslessly.

## DeepGEMM API (installed 0.1.4)
- `deep_gemm.fp8_gemm_nt(a, b, d, ..., compiled_dims='', disable_ue8m0_cast=False)`; scales
  passed as int32 select the packed path (no internal cast). `compiled_dims='nk'` gives the
  faster codegen here (measured 30.2/31.3us vs 32.4/33.4us default).
- `get_mn_major_tma_aligned_packed_ue8m0_tensor`, `pack_ue8m0_to_int` (`>>23` exponent, 4/int32),
  `ceil_to_ue8m0` — the reference packing math `candidate/scale_pack.cu` matches bit-for-bit
  (validated: `torch.equal` vs the C packer on both shapes).
- `docs/prior_knowledge.md`: an earlier decode experiment reached ~41% HBM via
  `compiled_dims='nk'` with packed UE8M0 — a *mechanism hint* (different contract), now
  confirmed directly on this frozen contract.

## KernelWiki / ncu-report-skill
The `ncu-report-skill` methodology (scope profiling to steady state, read the DRAM% : SM%
ratio, watch occupancy vs bandwidth binding) is applied in `artifacts/ncu/NCU_REPORT.md`.
KernelWiki and the ncu-report-skill were available for custom-kernel (Direction C) work; since
NCU showed Direction A is already DRAM-bandwidth-bound at ~52% of peak and clears the target,
no custom SM100 kernel was selected, so that reading did not gate any pursued work.

## Direction ranking (evidence-driven)
1. **Direction A — packed-UE8M0 dispatch (CHOSEN).** Lowest risk, an existence proof, a single
   mechanism for both shapes. Correctness is exact (calc_diff 0 — a format change of already-fp8
   values). The only engineering risk (per-call repack cost) was retired with a single fused
   CUDA-kernel launch. **Result: 38.29% / 37.51% HBM on the triple-gate median. Target met.**
2. Direction B — byte-efficient Triton (fused reduction / no-split-K / stream-K). Would help the
   seed's split-K partial round-trip, but unnecessary once A clears both shapes. **Not pursued.**
3. Direction C — custom SM100 CUDA/CuTe-DSL weight-stream kernel. The only route to push DRAM
   past ~52% of peak toward the roofline, but not required by the ≥35% target and highest
   correctness/effort risk. **Not pursued** (NCU shows A is already DRAM-bound with margin).
