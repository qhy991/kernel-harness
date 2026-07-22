# GLM-5.2 indexer K/weights prefill profiling report

**Production symbol:** `Indexer._fused_q_prepare_and_store`  
**Fixed-model point:** rank-local prefill `M=4096`  
**Projection:** BF16 `[4096,6144] @ [160,6144]^T`  
**Target:** NVIDIA B200 / SM100 (148 SMs)  
**Collection:** Nsight Systems 2025.6.3; Nsight Compute 2026.1.1  
**Date:** 2026-07-22

## Scope and provenance

The authoritative reconstruction uses
`nvidia/GLM-5.2-NVFP4@aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa`.
Its checkpoint headers and actual SGLang dispatch make `indexer.wq_b` an
unquantized BF16 linear. RoPE is interleaved with maximum position 1,048,576
and base 8,000,000; index K uses the default FP32 LayerNorm (`eps=1e-6`).
`fixed_model_contract_cpu.json` verifies these facts.

`harness/profile_indexer_region.py` invokes the real unbound SGLang method with
`ReplicatedLinear`/`UnquantizedLinearMethod`, the official RoPE wrapper, a real
alternate stream, a `ForwardContext`, and the complete page-64 uint8 K cache.
It is a world-size-1 production-shaped reconstruction on deterministic
synthetic tensors, not a full model-module request.

The corrected Nsys bundle ran through `with_flexible_gpu.sh` on physical GPU 1
(`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`). The preliminary single-stream
bundle ran through the wrapper on physical GPU 2
(`GPU-df8b1d78-b06c-39a2-54f0-66b9fabf3a99`). Comparisons never divide results
from different GPUs.

Earlier `nsys-stock`, `nsys-best`, `nsys-schedule-stock`, and `nsys-k-first`
reports used FP8 `wq_b` and generic RoPE. They are preserved but superseded for
region, stream, and Q/K conclusions. Only their isolated BF16
`wk_weights_proj` measurements transfer.

## Profiler-fidelity gate

The corrected stock profile is strongly perturbative:

| Measurement | Region latency |
|---|---:|
| In-capture CUDA event printed by `profile_indexer_region.py` | 0.885728 ms |
| Unprofiled stock baseline 1 | 0.135856 ms |
| Unprofiled stock baseline 2 | 0.140880 ms |
| Unprofiled stock baseline 3 | 0.137120 ms |

The Nsys run is 6.29x-6.52x the unprofiled medians. Therefore its 438.560 us
projected GPU span, 339.168 us inter-kernel gaps, 77.34% projected idle
fraction, and 1.165776 ms host range are instrumented-trace properties. They
must not be reported as the production idle fraction or as proof that launch
overhead binds the unprofiled path.

The trace remains useful for executable identity, launch order, grid, stream
assignment, and profiled kernel duration. Large matched profiler deltas can
corroborate an unprofiled A/B result, but profiler ratios do not replace that
result.

## Fixed-model operation map under Nsys

The corrected profile contains four operations, with no activation-quant
kernel before `wq_b`:

| Role | Stream | Grid X | Profiled duration | Profiled gap after prior kernel |
|---|---:|---:|---:|---:|
| BF16 `wq_b` GEMM | alternate | 512 | 43.008 us | — |
| BF16 `wk_weights_proj` GEMM | current | 128 | 17.088 us | 99.488 us |
| fused Q RoPE/quant/gate | current | 32,768 | 36.128 us | 190.400 us |
| fused K norm/RoPE/quant/cache store | alternate | 1,024 | 3.168 us | 49.280 us |

There is zero kernel-on-kernel overlap inside this perturbed capture. This
establishes what Nsys observed, not that unprofiled production has zero overlap.
The source-level dependency chain is still exact: alternate-stream BF16 `wq_b`
is joined before Q; current-stream BF16 `wk_weights_proj` is joined before K;
the method finally waits for K before returning.

Raw reports are `reports/nsys-exact-bf16-wq-stock.nsys-rep` and
`reports/nsys-exact-bf16-wq-torch-mm.nsys-rep`; parsed rows are in
`analysis/exact_bf16_wq_range_analysis.json`.

## Matched candidate profiles

### Direct `torch.mm`

Under the same Nsys configuration, direct `torch.mm` launches the same four
operation classes and introduces no adapter kernel. Its instrumented projected
span is 0.996571x stock, host range 0.969535x, and narrow BF16 kernel duration
1.011236x. Those near-unity values are descriptive only; the authoritative
unprofiled fused prepare/store A/B results are 1.009863x, 0.980541x, and 0.997941x, so
no repetition reaches 1.03x.

### Preliminary single-stream branch

Under Nsys, the preliminary single-stream branch puts all four kernels on the current
stream. Its kernel sum is 0.998090x the matched dual-stream capture, while its
instrumented span grows 1.879452x and its host range grows 1.474837x. The
absolute spans are perturbed, but this large regression agrees with two of the
three unprofiled paired results (0.974558x, 1.201739x, 0.971418x). That candidate
also substituted `_BackendLinearMethod -> functional.linear` for the stock
`UnquantizedLinearMethod`, so the device ordering is valid but the host and
unprofiled deltas are not schedule-only attribution. The one favorable run has
very wide tails and is not promotable; the hardened campaign uses an exact
stock-linear schedule control.

Raw reports are `reports/nsys-exact-single-stream-stock.nsys-rep` and
`reports/nsys-exact-single-stream-single-stream.nsys-rep`; parsed rows are in
`analysis/exact_single_stream_range_analysis.json`.

## Isolated BF16 projection NCU

`reports/full-stock-wk-m4096.ncu-rep` profiles the same isolated
M4096/N160/K6144 BF16 projection and library kernel seen in the corrected Nsys
operation map:

| Dimension | NCU evidence |
|---|---|
| Launch geometry | 128 CTAs, 0.865 waves/SM on 148 SMs; 20 SMs receive no CTA |
| Resources/occupancy | 255 registers/thread, 224,760 B shared memory/CTA, 12.5% theoretical and 8.84% achieved occupancy |
| Compute | 38.81% SM throughput; tensor pipe 26.64% of elapsed peak |
| Memory | 41.83% DRAM throughput, 3.205 TB/s read bandwidth |
| Stall/SASS | 499/648 attributed samples at `NANOSLEEP.SYNCS` after `SYNCS.PHASECHK.TRANS64.TRYWAIT` |

The 128-CTA grid, composed of two-CTA cooperative groups, and synchronization explain why a different
narrow-N tactic was worth testing. They do not predict a target-subregion win:
direct TGV, every FlashInfer tactic, and direct ATen all lose or remain neutral
in unprofiled A/B measurements.

The exact-Q/K NCU bundle is
`../../evidence/glm52_prod_05_indexer_k_weights_prefill/run_exact_ncu_campaign.sh`.
Three scheduler attempts returned exit 75 while the four-GPU lane held priority;
no corrected Q/K NCU report was produced. Archived Q/K counters from the
wrong-RoPE reconstruction are not substituted.

## Critical-path conclusion

The source dependency graph has two max-gated stages:
`max(wq_b, wk_weights_proj)` followed by `max(Q, K)`. In the corrected capture,
`wq_b` (43.008 us) is longer than wk (17.088 us), and Q (36.128 us) is longer
than K (3.168 us). The capture-local longer-branch chain is therefore wq_b + Q,
79.136 us or 79.6% of its 99.392 us kernel sum; the targeted wk + K work is on
the shorter overlap branches. This is a topology plus capture-local diagnosis,
not an absolute unprofiled timing decomposition.

Because CUPTI expands the region more than sixfold, its 3.168 us K duration
cannot be divided by the unprofiled 0.135856-0.140880 ms region to construct a
production speedup bound. The available evidence
cannot safely localize the remaining unprofiled time among launch gaps, device
work, and overlap. The absolute bottleneck diagnosis is therefore
`none-identified`, not launch-overhead.

The old independent K GEMM does not transfer for a more direct reason: it is
not the reached implementation. Production folds K into the BF16 N160
projection and a short fused normalize/RoPE/quant/cache-store kernel. Every
measured replacement of the reachable BF16 projection regresses or stays below
the gate. The preliminary stream trial is also non-promotable; its exact
schedule-only control is delegated to the hardened campaign.

No candidate is promoted. Stock dual-stream SGLang remains the only enable and
fallback policy. A future whole-region fusion or lower-overhead instrumentation
experiment would need fresh fixed-model evidence and real TP8 validation; the
current trace does not authorize either conclusion or implementation.

## Distributed boundary

The first locked four-GPU attempt used a TP4/DP1/EP1 script and failed during
distributed initialization before a request; it is not valid TP4/DP4/EP4
evidence. The reproduction script is corrected to TP4/DP4/EP4 with four
concurrent local-M4096 requests and still requires a successful locked retry.
The production TP8/DP8/EP8 real-checkpoint numerical and end-to-end gate needs
eight B200s and remains externally unavailable. Neither lane is weakened or
relabeled.
