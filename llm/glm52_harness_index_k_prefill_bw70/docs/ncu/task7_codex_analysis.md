**RECOMMENDATION**

Yes, the highest-ROI lever is to stop `fp8_gemm_nt` from doing the generic f32-scale transform path and feed already packed UE8M0 scale tensors with `disable_ue8m0_cast=True`.

But the important qualifier is: this only wins if the per-call pre-pack path is materially cheaper than the current internal transform. If you simply call `transform_sf_into_required_layout(...)` inside `run()` before `fp8_gemm_nt(..., disable_ue8m0_cast=True)`, you have probably only moved the same 24-29 us chain earlier in the span. That will not hit target.

The recommended next experiment is:

1. Per call, convert `x_scale` and `w_scale` into DeepGEMM’s exact packed UE8M0 TMA layout.
2. Use DeepGEMM’s own direct packed-layout helper first, especially `get_mn_major_tma_aligned_packed_ue8m0_tensor`, not a hand-written CUDA kernel as the first attempt.
3. Call `fp8_gemm_nt((x_fp8, x_sf_packed), (w_fp8, w_sf_packed), out, compiled_dims="mnk", disable_ue8m0_cast=True)`.

This is plausible to reach `<=77.29 us` only if total scale prep drops from `~24-29 us` to roughly `<=4 us` over the measured span. The GEMM alone is `73.22 us`, leaving only `~4.07 us` for all remaining visible kernels and launch overhead. So the target is not “reduce scale prep somewhat”; it is “almost eliminate the current transform path.”

**MECHANISM**

Your NCU evidence says the actual GEMM is already good:

`73.22 us` GEMM only  
HBM% = `432,799,936 / (73.22e-6 * 8e12) = ~73.9%`

The failing total is caused by the pre-GEMM scale path:

`~97.5 us` measured span  
HBM% = `432,799,936 / (97.5e-6 * 8e12) = ~55.5%`

The required target span is:

`432,799,936 / (0.70 * 8e12) = 77.29 us`

So with the current GEMM at `73.22 us`, allowable non-GEMM visible work is:

`77.29 - 73.22 = 4.07 us`

That makes scale-prep removal the only credible lever. Tuning `compiled_dims`, `num_sms`, and PDL already only recovered `~2.5%`, which is consistent with the GEMM being close enough and the launch/transform chain dominating.

Architecturally, this also matches SM100 behavior. Blackwell `tcgen05.mma.kind::f8f6f4` consumes native block-scale descriptors in UE8M0/TMEM-related layout. DeepGEMM therefore has to turn f32 sideband scales into packed UE8M0 layout before the MMA can consume them. The f32 scales are not the fast-path representation.

The 5 kernels split as follows:

`deep_gemm::pack_fp32_into_ue8m0`  
DeepGEMM CUDA layout/packing kernel. It packs exponent-only f32 scale values into 4x UE8M0 bytes per `uint32_t`.

`deep_gemm::transpose_and_pack_fp32_into_ue8m0`  
DeepGEMM CUDA layout/packing kernel. It transposes into MN-major TMA-aligned layout and packs UE8M0 in one kernel.

`elementwise_kernel_with_index`  
Torch-side indexing or indexed elementwise helper, likely from generic reshape/index/padding/layout construction in the transform path.

`at::vectorized_elementwise_kernel`  
Torch-side elementwise helper.

`at::vectorized_gather_kernel`  
Torch-side gather helper.

The existence of both DeepGEMM CUDA pack kernels and Torch gather/elementwise kernels strongly suggests the internal `transform_sf_into_required_layout` path is generic and does more than the exact minimal conversion needed for this fixed shape. Passing scales in already packed, TMA-aligned form should let `disable_ue8m0_cast=True` skip that path. Passing merely reshaped f32 scales will not.

**RISKS**

The main correctness risk is layout contract mismatch, not numeric mismatch.

Reproducing DeepGEMM’s f32-to-UE8M0 cast is numerically acceptable under your rules because DeepGEMM already does that cast internally and `calc_diff == 0` when reproduced exactly. The dangerous parts are:

1. Wrong exponent rounding rule. DeepGEMM’s Python utility `ceil_to_ue8m0` uses abs, exponent extraction, mantissa-ceil, clamp `[1,254]`. The CUDA pack kernels assert that incoming f32 values already have zero sign and zero mantissa, meaning raw arbitrary f32 scale values cannot be blindly packed unless the same ceil-to-UE8M0 step has happened.

2. Wrong TMA-aligned MN-major layout. The layout is not just contiguous packing. The DeepGEMM kernel aligns MN to a TMA element boundary and stores packed K groups in the layout expected by the SM100 GEMM.

3. Wrong A-vs-B interpretation. `x_scale` is `[65536,48]`; `w_scale` is `[1,48]` for one 128-wide N block. The GEMM may expect different `mn`, grouping, or transposed treatment for A and B scale descriptors. Accidentally treating weight scale as `[128,48]`, broadcasting at the wrong stage, or packing with the wrong MN dimension can silently produce wrong outputs.

4. Private API stability. `disable_ue8m0_cast=True` plus packed scale tensors is a pinned-version contract. It is acceptable under your rules, but it must be tied to DeepGEMM `0.1.4`/`0.1.4.post1` and validated by NCU plus correctness.

5. If the direct helper still launches the same slow path, the optimization is a no-op under the harness because the span includes all kernels in `run()`.

**DE-RISKING_STEPS**

First use DeepGEMM’s own direct packed helper, not a hand-written fused kernel. Specifically test the `_C`/public wrapper path behind `get_mn_major_tma_aligned_packed_ue8m0_tensor(sf)` for both scale tensors, then call the GEMM with `disable_ue8m0_cast=True`.

Profile that exact variant with NCU/CUPTI and verify the pre-GEMM kernel list. Success means the Torch kernels disappear and the scale path becomes either zero visible kernels or only one/two short DeepGEMM packing kernels. Failure means you still see the same `pack_fp32_into_ue8m0`, `transpose_and_pack_fp32_into_ue8m0`, `elementwise`, and `gather` chain.

Correctness checks should be staged:

1. Compare output against baseline `fp8_gemm_nt(..., disable_ue8m0_cast=False)` on the same fresh inputs.
2. Require all three correctness layers and `deep_gemm calc_diff <= 5e-6`.
3. Recheck after timing on fresh inputs, as your harness already requires.
4. Add shape assertions for packed scale dtype, dimensionality, alignment, and no mutation/aliasing.
5. Record that the only numerical transform is DeepGEMM-equivalent f32-to-UE8M0 ceil/pack, not re-quantization of FP8 operands.

If the direct helper still costs too much, the next legal lever is a custom single fused scale-prep kernel that performs, per call, exactly:

f32 scale read -> DeepGEMM-equivalent UE8M0 ceil/exponent pack -> MN-major TMA-aligned store

That fused kernel is legal under your rules if it is lossless relative to DeepGEMM’s own f32-to-UE8M0 cast semantics and does not cache or mutate inputs. It is risky because any layout discrepancy breaks correctness, so it should only come after proving the helper path cannot meet the timing target.

**NO_GO_BOUND**

The evidence-backed bound is:

`T_total >= T_gemm + T_visible_scale_prep`

With current NCU:

`T_gemm = 73.22 us`  
`T_target = 77.29 us`  
Allowed scale/prep/launch budget = `4.07 us`

If the only legal packed-scale preparation available inside `run()` still launches DeepGEMM’s current f32-scale transform chain at `~24-29 us`, then:

Best-case total = `73.22 + 24 = 97.22 us`  
Worst/current-like total = `73.22 + 29 = 102.22 us`

That corresponds to roughly `53-56% HBM`, not `>=70%`.

So the no-go bound is: **without replacing or bypassing the f32-scale transform path so that visible per-call scale prep is `<=4.07 us`, this candidate cannot reach `<=77.29 us` under the frozen harness.**
