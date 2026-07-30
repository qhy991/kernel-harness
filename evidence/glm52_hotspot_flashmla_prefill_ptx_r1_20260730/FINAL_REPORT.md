# flashmla_prefill_ptx_r1 — FINAL REPORT

## Disposition: `external-acceptance-candidate` — default **off**

Every locally runnable lane passes at all three locked prefill M. Checkpoint-
backed TP8/DP8/EP8 acceptance remains external and is **not** claimed; the
production default stays off.

| M | graph LEAF vs stock | graph REGION vs stock | bit-exact | eager stock-fallback |
|---:|---|---|---|---|
| 1024 | **1.0450 – 1.0492** | **1.0481 – 1.0516** | yes | yes |
| 2048 | **1.0712 – 1.0725** | **1.0710 – 1.0741** | yes | yes |
| 4096 | **1.0892 – 1.0975** | **1.0947 – 1.0976** | yes | yes |

Floor 1.03; min–max over four estimators × three series × 50 AB/BA graph pairs,
one lease, one B200, same-binary null ±0.15%.

## What the candidate is

`b3_b5_native_exact`: the direct packed `cvt.rn.bf16x2.e4m3x2` FP8→BF16
conversion plus the exact V32 / top-k-2048 / page-64 / no-extra-KV / no-sink
compile-time specialization of the SM100 head-64 FP8 sparse MLA template,
selected only under CUDA-graph capture through the SGLang `dsa_prefill_attn`
hotspot spec. Registers 168, 0 spills, unchanged barriers, shared footprint,
gather count and TMA topology; −760 static instructions (F2FP 400→272,
LDG 28→12) against upstream. The stock combine is untouched.

## The three findings that decided this goal

**1. Prefill `flashmla_kv` runs the *decode* kernel.** SGLang's
`_forward_flashmla_kv` serves both phases through the same
`flash_mla_with_kvcache` entry, so prefill lands on
`sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel` — the exact
template the decode campaign edits — with batch = local extend tokens. The
`csrc/sm100/prefill/sparse/` subtree belongs to the *other* API
(`flash_mla_sparse_fwd`) and is not on this path. An inherited evidence summary
asserted the opposite; the torch-profiler kernel names and the production S=64k
nsys capture settle it. Only the decode host guard had to be replaced.

**2. The roofline screen said "go" before any identity was spent.** Stock
prefill sits at **41% of the machine-measured dense BF16 peak** (1620.9 TFLOP/s
on this B200), flat across M=1024/2048/4096 — the kernel issues BF16 `tcgen05`
UMMA after dequantising FP8 KV, so BF16 is the right ceiling and real throughput
headroom exists. The same screen is what ended `fp8_o_proj_prefill_ptx_r1` early;
running it first is what made this goal cheap.

**3. The winning mechanism inverts between decode and prefill.** Porting the
accepted decode P1 (hypothesis 1) works and clears the floor — but a four-arm
ablation in one lease shows it is **~2% slower than the decode-*rejected*
`b3_b5` composite at every prefill M** (`p1/b3_b5` = 0.978–0.982 against a
±0.15% null; device chain 1598 µs vs 1564 µs at M=4096). The kernel is a
persistent 148-CTA grid whose per-CTA work scales with batch: at decode M16 each
CTA sweeps ~4 KV blocks, so an exposed scattered-global round trip on the index
warp dominates and relocating it wins while deleting instructions buys nothing;
at prefill M4096 each CTA sweeps ~900 blocks in steady state, so the round trip
is already pipelined and relocating it merely loads the throughput-critical
dequant warpgroup, while cutting issue pressure is what pays.

Had the port been shipped on hypothesis 1 alone — which the plan permitted — the
deployed candidate would have been the worse of the two at every bucket. The
second identity was spent on that ablation rather than on a new mechanism.

## Deliverables

Source (all committed locally, nothing pushed):

* **FlashMLA** `goal/glm52-hotspot-flashmla-prefill`: `csrc/glm52_hotspot/`
  `api_prefill.cpp` (prefill host ABI, fail-closed), `v32_prefill_identity.cu`
  (control), `v32_prefill_p1_consumer_scale.cu` (identity 1),
  `v32_prefill_b3_b5_native_exact.cu` (identity 2, selected). The upstream
  device template and the stock combine are untouched.
* **SGLang** `goal/glm52-hotspot-flashmla-prefill`: `dsa_prefill_attn` hotspot
  spec (`registry.py`), `try_dispatch_flashmla_sparse_prefill` + fail-closed
  prefill ABI gate (`dispatch.py`), provider callback (`hotspot_provider.py`),
  `SGLANG_GLM52_FLASHMLA_PREFILL_GRAPH_ONLY` (`config.py`, default on), and the
  `forward_extend` wiring (`dsa_backend.py`). 8 new CPU contract tests; 28 pass.
* **Kernel-Harness** `goal/glm52-hotspot-flashmla-prefill`: the provider, the
  roofline screen, the leaf gate, the region/graph-only gate, the mechanism
  ablation, the kernel-identity proof, and the one-lease campaign driver.

Evidence in this directory: `01_reachability_and_roofline.md`,
`02_attempt_ledger.md`, `03_results.md`, plus raw
`roofline_screen_causal_local.json`, `leaf_all_buckets.json`,
`region_all_buckets.json`, `mechanism_ablation.json`,
`kernel_identity_m4096.json`, `out_of_contract_probe.json`, and `binary/`
(SASS, per-kernel ptxas resources, instruction mix, `.so` sha256).

## Enable (explicit, never default)

```bash
export SGLANG_GLM52_OPT=1
export SGLANG_GLM52_OPT_PROFILE=hotspot_candidates
export SGLANG_GLM52_OPT_OPS=flashmla_sparse_prefill
export SGLANG_GLM52_HOTSPOT_MODULE=<kernel-harness>/serving_native/candidates/flashmla_sparse_prefill_provider.py
export GLM52_FLASHMLA_PREFILL_VARIANT=b3_b5_native_exact
export SGLANG_GLM52_FLASHMLA_PREFILL_GRAPH_ONLY=1     # default
```

Serve with `--dsa-prefill-backend flashmla_kv` and the same TP/DP/EP topology as
the reference arm. `dsa_prefill_attn` is recognised but **never** default-
selected: enabling the hotspot profile for decode work does not activate it.
Rollback is unsetting `SGLANG_GLM52_OPT_OPS`.

## Limits of this claim — read before promoting

* **Single-host, single-GPU.** No checkpoint is available (`GLM-5.2-NVFP4` dir
  empty) and this host has 4 B200s, so there is no live TP8/DP8/EP8 run, no live
  indexer top-k distribution, and no end-to-end serving metric. The claim is a
  leaf-and-region claim at the production ABI, not a serving win.
* **Synthetic index tables.** Production-shaped (trailing causal + strided
  long-range, ~94%-L2-hit-like locality) and bracketed by a random control, but
  not live indexer traffic. The harness reproduces the *decode* production spans
  to within 4% (17.83/12.31 µs at M16 vs the recorded 17.5/12.5), which is the
  fidelity evidence.
* **Bounded e2e ceiling.** dsa_prefill_attn is ~27–30% of the stock prefill
  *compute* layer, but the S=64k serving capture is ~79% communication, where
  DSA MLA is 2.8% of GPU kernel time. A ~9% kernel win therefore bounds
  end-to-end at well under 1% on that capture; a whole-model 1.00× is a
  legitimate outcome and would not contradict this report.
* **Locked buckets only.** M ∈ {1024, 2048, 4096}; every other extent, phase,
  dtype, stride or geometry falls back to stock before any launch.
* **Prefill only.** Decode `dsa_decode_attn` is untouched and keeps its own
  P1+combine_c2 stack; the two specs are independent and the prefill op is not
  default-selected.

## Environment

B200 sm_100, CUDA 13.2 (nvcc) / torch 2.11.0+cu130, sgl-kernel 0.4.4,
CUTLASS pinned `147f5673`. Free disk closed at 7.9 GiB — below the 8 GiB floor,
driven by activity outside this task (this task's caches total 7.7 MiB); no
further build variants were created after that point.
