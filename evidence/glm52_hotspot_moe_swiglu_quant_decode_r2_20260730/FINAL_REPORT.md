# GLM-5.2 MoE SwiGLU + packed FP8 quant decode — region rescue round-2

## Terminal disposition

**`no-replacement`.** The production default stays stock; the candidate ships
default-off behind the `hotspot_candidates` profile.

The mandatory `stock W13 → act/quant → stock W2` containing region does not
reach 1.03 in any required bucket, and — the decisive finding of this round — it
**cannot**, for any identity confined to the activation node while W13 and W2
stay stock.

## What round-2 was asked to do

Goal-25 built a correct fused SwiGLU + packed-UE8M0 activation/quant kernel that
wins the CUDA-graph leaf by 1.51–1.64x, but all ten containing-region lanes
failed at ~1.017–1.020x. This round was a region rescue: carry that leaf winner
forward and land ≤2 region-oriented identities so the region clears 1.03.

## The structural result

Before building anything, the region's Amdahl ceiling was measured on this
checkout by capturing the region twice — once with the stock activation node and
once with that node simply absent, W2 fed a frozen `down_input`/`down_input_scale`
pair from a real prior stock call so the packed ABI is identical. That arm is a
control, never a candidate; its numerics are stale by construction.

| Bucket | region p50 | ceiling p50 | ceiling worst estimator | ≥1.03? |
| --- | ---: | ---: | ---: | --- |
| M16/em4 | 221.0–224.5 us | 215.1–218.0 us | 1.027035 | no |
| M16/em5 | 221.4–225.0 us | 215.3–217.5 us | 1.028162 | no |
| M32/em8 | 222.2–225.5 us | 216.1–218.8 us | 1.024749 | no |
| M32/em9 | 221.3–224.2 us | 214.9–216.6 us | 1.030086 | marginal |

**Deleting the activation node outright fails the required per-series
four-estimator 1.03 gate in three of the four required buckets**, and clears it
in the fourth by 0.0009x — inside the ±0.4% identity-control band.

The arithmetic: the region is ~221 us and the activation contributes ~7 us
(~3.1%). Clearing 1.03 needs ~6.4 us removed, i.e. ≥ ~92% of the activation's
in-region cost, leaving a node costing ≲0.5 us. That is below the plausible floor
for a dependent graph node that must still read 1.31 MB after one HBM round trip.

Overlap does not escape the bound: a PDL/epilogue-repacking candidate still
occupies a node in the same serial `W13 → act → W2` dependency chain, so its
region time cannot fall below the arm that runs no activation work at all.

Capture order had to be handled first — an unbalanced probe measured the third
capture of the *same* callable running ~0.7% slower than the first. The recorded
runs use the harness runner's balanced R,C,C,R plan with per-arm round robin,
which recentres the identity control to ±0.4%.

## The identity that was landed and measured

One region identity, both halves of the plan's bounded hypothesis (1):
**valid-CTA launch packing** (host-known `M * topk` grid instead of the padded
8192-CTA slab grid) **with stock PDL placement** (mask scan before `gdc_wait`,
`gdc_launch_dependents` before the stores). Delivered as a fourth SGLang API-v1
`infini_kernel` hotspot op (`moe_act_quant`, `graph_only=True`, fail-closed,
default off) at the real production call site, with a Triton kernel whose cubin
symbol is `infini_kernel_glm52_moe_swiglu_quant_decode_validcta`.

| Bucket | M | graph leaf pooled | leaf worst | region pooled | **region worst** | identity control |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| em4 | 16 | 1.3210 | 1.2135 | 1.0203 | **1.0179** | [1.0030, 1.0066] |
| em5 | 16 | 1.1682 | 1.1451 | 1.0198 | **1.0156** | [0.9997, 1.0078] |
| em8 | 32 | 1.1818 | 1.1599 | 1.0203 | **1.0182** | [1.0004, 1.0060] |
| em9 | 32 | 1.2220 | 1.2000 | 1.0172 | **1.0100** | [0.9983, 1.0089] |

Gates A–F pass in every bucket. **Lane G, the containing region, fails in every
bucket.** Region p50 improves 223.4→219.3 us at em4: ~4.1 us of the ~7 us
available, an honest improvement that is not 3%.

Correctness is bit-exact in 8/8 cases — FP8 bytes and packed UE8M0 scale words
identical to stock on the frozen decode mask and six adversarial masks, with
inactive rows keeping their poison, including two masks carrying more live rows
(600, 640) than the M32 grid. The region graph has three kernel nodes in both
arms with the same ordered W13/W2 neighbours; only the activation node differs.
No scale adapter, transpose, second pack kernel, zero-fill, host count read, or
extra launch.

No second identity was built: the plan gates hypothesis (2) on hypothesis (1)
showing "clear region headroom", and the ceiling shows none for any
activation-only change.

## Two defects found and fixed on the way

1. **Correctness comparator.** Comparing whole output tensors from the
   production helper fails on uninitialized inactive rows — it allocates with
   `torch.empty`, so even the all-zero mask "failed" when neither arm writes
   anything. Goal-25's ledger records the same trap. Replaced with live-row
   comparison for the helper path plus identically poisoned buffers for a
   full-tensor comparison.
2. **Silent row truncation.** A fixed `M * topk` grid drops rows whenever a mask
   carries more live rows than the host hint, and the host cannot detect that
   without a device read. The kernel is now a strided persistent loop with the
   first iteration peeled, so the frozen one-row case stays straight-line (a
   bare loop measured ~2x slower) and over-subscribed masks stay correct.

## The only remaining lever

Moving the activation *out* of its own node — a W13-epilogue or W2-prologue
fusion that also eliminates the BF16 intermediate — is the sole direction that
can beat the ceiling, because it is the only one that removes a node from the
serial chain. This plan freezes both GEMMs stock for attribution, so it is out of
scope here. The campaign's own priority list already ranks that boundary/fusion
change above further leaf tuning; this round's ceiling measurement is the
quantitative reason why.

## Production policy

```bash
export SGLANG_GLM52_OPT=0          # default: stock
# candidate requires all of:
#   SGLANG_GLM52_OPT=1
#   SGLANG_GLM52_OPT_PROFILE=hotspot_candidates
#   SGLANG_GLM52_OPT_OPS=moe_swiglu_quant
#   SGLANG_GLM52_HOTSPOT_MODULE=<provider path>
```

Unsupported clamp/alpha/swiglu-limit/swizzle/unpacked-scale requests, a missing
mask, an eager call, or any shape/stride/dtype mismatch return to stock before a
provider launch. After the provider is invoked its errors propagate; stock is
never retried.

TP8/DP8/EP8 checkpoint-backed acceptance is not available on this four-GPU host
and is irrelevant here: the local region gate already fails.

## Revisions and environment

- kernel-harness `goal/glm52-hotspot-moe-swiglu-decode`: `1ec3cc1` (ceiling
  probe), `5ac6491` (provider + contracts), `b2fc71c` (comparator + peel)
- sglang `goal/glm52-hotspot-moe-swiglu-decode`: `d1cf1907b`
  (`moe_act_quant` graph-only dispatch)
- B200 sm_100, CUDA 13.2, PyTorch 2.11.0+cu130, Triton 3.6.0
- Free disk stayed at 8–10 GiB throughout, at the plan's floor. The pressure is
  host-wide (`/tmp` alone is 13 GiB); this task's own caches total under 1 MiB,
  and nothing outside them was written or deleted.
- Nothing was pushed; no installed package or historical worktree was modified.

## Artifacts

- `01_region_headroom_ceiling.md` + `ceiling_probe_balanced/`, `ceiling_probe/`
- `02_region_identity_measured.md` + `graph_only_contract/`
- `run_ceiling_probe.sh`, `run_graph_only_contract.sh`
