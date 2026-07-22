# Validation matrix and fallback policy

| Contract | Evidence | Status |
|---|---|---|
| Reached callable | Static SGLang trace identifies eager `Indexer.forward_cuda -> Indexer._fused_q_prepare_and_store`; corrected runtime traces call that real unbound method | Partial: production-shaped rank-local reconstruction only; no live model route |
| Fixed checkpoint | Pinned config and ranged safetensors headers at `nvidia/GLM-5.2-NVFP4@aec724e8...` | Pass (`fixed_model_contract_cpu.json`) |
| Fixed shape/ABI | BF16 `x[4096,6144]`, BF16 `q_lora[4096,2048]`, BF16 `wq_b[4096,2048]`, BF16 fused weight `[160,6144]`, FP8 Q, FP32 gates, page-64 uint8 cache | Pass (`exact_bf16_wq/runtime_abi_trace_*.json`) |
| Quantization resolution | ModelOpt ignore list covers `self_attn`; actual SGLang config resolves `indexer.wq_b` to `UnquantizedLinearMethod`; checkpoint header is BF16 | Pass |
| RoPE/norm | Official default interleaved RoPE uses max position 1048576/base 8000000; absent norm field selects FP32 LayerNorm eps 1e-6 | Pass |
| Numerical Q/gates | Saved results have one pre-timing reference/candidate comparison on fixed deterministic tensors; dtype/shape exact, floating rtol/atol 2e-2 | Pass at the recorded limited scope; hardened post-series fresh-seed check still needs a new GPU artifact |
| Full cache mutation/content | Entire page-64 cache is poisoned before each invocation outside timing; candidate/reference uint8 cache is compared byte-exact, including scale bytes | Pass |
| Checkpoint fused wk loader | CPU test covers BF16 K/gate row placement, the block-FP8 dequantization call and weight/scale rendezvous, BF16 output dtype, pending pair handling, and fail-closed fallback | Pass (`loader_contract_cpu.json`); the dequantizer itself is mocked |
| Eager stream semantics | Real alternate stream, production `enable_dual_stream=True`, final current-stream wait; corrected Nsys identifies BF16 wq, BF16 wk, Q, K | Pass for source/reconstruction mapping; Nsys overlap/gaps are capture-local because event latency is perturbed 6.29x-6.52x |
| Backend candidates | TGV and direct ATen measured in repeated paired corrected fused prepare/store runs | No stable >=1.03x win |
| Stream configuration | Preliminary single-stream path measured three times with a matched profiler configuration; it also changed the linear-method adapter | Exploratory rejection only; exact stock-linear schedule control is in the immutable campaign |
| CUDA graph behavior | Static config/source mapping resolves the fixed lane eager; no candidate is enabled in graph replay and the source trial is reverted | No source regression; no live graph/eager replay obtained |
| Added synchronization | Final SGLang source equals stock; external candidates add no production synchronization | Pass |
| LoRA | Fixed recipe disables LoRA. Static audit found a pre-existing stale fusion-flag import, so no LoRA compatibility claim is made | Out of scope; deployment warning |
| Score/top-k + selected DSA attention containing path | Static source mapping only; the named benchmark ends at fused prepare/store | Not obtained; no candidate reached this acceptance lane |
| Four-rank live request | First locked attempt was invalid TP4/DP1/EP1 and failed before health/request; script is corrected to TP4/DP4/EP4 + DeepEP + DP attention | Not obtained; corrected locked retry pending |
| Eight-rank production request | Fixed acceptance is TP8/DP8/EP8; host exposes four B200s | External validation blocker; never weakened or relabeled |
| Profiler fidelity | Corrected Nsys in-capture event 0.885728 ms vs unprofiled stock 0.135856-0.140880 ms | Absolute gaps/idle fraction excluded; identity/order/grids/streams and instrumented-relative facts only |
| Source provenance | Saved campaign recorded dirty/untracked goal files but no candidate/runner SHA | Performance evidence is provisional; immutable rerun required for exact source provenance |
| Superseded evidence | Root-level prepare/store/K-before-Q/post-revert and old Q/K NCU used wrong FP8 wq/generic RoPE | Excluded from final fixed-model claims (`SUPERSEDED_CAMPAIGN.md`) |

## Exact enable/fallback policy

- `SGLANG_GLM52_OPT=0` remains the reference and final policy.
- No new production environment variable, registry entry, shape guard, or
  call-site enables a candidate.
- Trial commit `a75a772a2` is undone by `2fbd443a1`; final SGLang source is
  stock.
- Candidate files are reproduction tools only.
- Every shape, dtype, graph mode, and topology therefore falls back to stock
  SGLang.

The missing containing and TP8 gates prevent an end-to-end acceptance claim.
They do not hide a promotable local win: every corrected candidate already
fails the necessary stable rank-local fused prepare/store inner gate.
