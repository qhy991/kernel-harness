# Round-2 attempt ledger

## 1. CPU audits before any GPU work

Read the plan, the three inherited common-rule files, the Goal-25 plan and its
full evidence set (final report, performance tables, attempt ledger,
reachability/ABI capture), and the campaign's `infini_kernel_hotspot_e2e.md`.

Confirmed on this checkout: B200 sm_100, CUDA 13.2, PyTorch 2.11.0+cu130,
Triton 3.6.0. Confirmed the production route reaches
`_varlen_deep_gemm_silu_mul_quant` → `silu_and_mul_masked_post_quant`
(JIT-EP-activation branch) and that **no** `infini_kernel` hook existed at that
node — the API-v1 provider had exactly three ops.

Recorded a discrepancy worth keeping: the campaign ranks this hotspot from a
whole-server capture where MoE activation/quantization is 7.2% of summed GPU
kernel time. Inside the *decode* `W13 → act → W2` region the plan actually gates
on, the same node is ~3.1%. Both are true; only the second one is the gate.

## 2. Region headroom ceiling — the decisive measurement

Hypothesis: before building another activation kernel, bound what *any*
activation-only identity can deliver.

Method: capture the region twice — with the stock activation node, and with that
node absent (W2 fed a frozen `down_input`/`down_input_scale` pair from a real
prior stock call, so the packed ABI is identical and only freshness differs). A
control, never a candidate.

First probe exposed a measurement defect rather than a result: the third capture
of the *same* callable ran ~0.7% slower than the first. Re-ran with the harness
runner's balanced R,C,C,R capture plan and per-arm round robin, which recentred
the identity control to ±0.4%.

Outcome: **deleting the activation node reaches only 1.0247–1.0301 on the
weakest required per-series estimator — below 1.03 in three of the four required
buckets**, and clears the fourth by 0.0009x, inside the noise band. Clearing 1.03
needs ≥ ~92% of the activation's ~7 us in-region cost removed, leaving a node
costing ≲0.5 us.

Decision: proceed with exactly one region identity so the disposition rests on a
measured attempt, and do not open a second — the plan gates hypothesis (2) on
hypothesis (1) showing clear region headroom, and there is none.

## 3. Region identity #1 — valid-CTA launch packing with stock PDL placement

Outcome: **correct, bit-exact, graph-leaf win, containing-region failure;
abandoned.**

Both halves of the plan's hypothesis (1) in one identity: the host-known
`M * topk` grid replacing the padded 8192-CTA slab grid, and stock's PDL
structure preserved (mask scan before `gdc_wait`, `gdc_launch_dependents` before
the stores). Landed as a fourth API-v1 hotspot op `moe_act_quant`, graph-only,
fail-closed, default off, at the real production call site, with a Triton kernel
whose cubin symbol is `infini_kernel_glm52_moe_swiglu_quant_decode_validcta`.

Graph leaf pooled 1.17–1.32x (passes). Graph containing region pooled
1.017–1.020, weakest estimator 1.010–1.018 — **fails 1.03 in all four buckets**,
inside the ceiling that predicted it. Region p50 223.4 → 219.3 us at em4: ~4.1 us
of the ~7 us available.

## 4. Defects found and fixed during the attempt

### Correctness comparator compared uninitialized memory

The first GPU lease failed all eight correctness cases — including the all-zero
mask, where neither arm writes anything. The production helper allocates its
outputs with `torch.empty`, so rows outside the mask are uninitialized. Goal-25's
ledger records the same trap.

Fixed with two complementary checks: the production-helper path compared on live
rows only (validating the real call site and its returned views), plus both arms
writing into identically poisoned buffers so the full tensor — live and inactive
alike — must match byte for byte, with an untouched expert probed directly to
prove neither arm zero-fills the slab. 8/8 cases then pass bit-exact.

### A fixed valid-CTA grid can silently truncate

A grid of exactly `M * topk` drops rows whenever a mask carries more live rows
than the host hint, and the host cannot detect that without a device read. The
kernel became a strided persistent loop. Two adversarial masks (600 and 640 live
rows, both over the M32 grid of 256) were added to lane D to exercise the tail.

### The strided loop cost ~2x

A bare `while` left the two 4 KB loads and the whole per-group reduction inside a
runtime-trip-count loop, measuring ~2x slower than the Goal-25 kernel it was
ported from. Moved the body to a jit'd device function and peeled the first
iteration, so the frozen one-row-per-program case is straight-line again and the
loop remains only as the over-subscribed tail. Graph leaf improved from
1.15–1.20x to 1.17–1.32x pooled.

## 5. Not attempted, and why

- **Second Triton/CUDA tile.** Forbidden by the plan unless hypothesis (1) shows
  clear region headroom. The ceiling shows none.
- **W13-epilogue or W2-prologue fusion.** The only lever that can beat the
  ceiling, because it is the only one that removes a node from the serial chain.
  This plan freezes both GEMMs stock for attribution, so it is out of scope. It
  is recorded as the sole remaining direction.

## 6. Terminal decision

All four candidate containing-region lanes fail the per-series four-estimator
1.03 rule, and the independently measured ceiling shows the gate is unreachable
for any activation-only identity under "keep W13/W2 stock". Round-2 terminates
as **no-replacement**, production default off.

No prohibited host count read, FP32 scale adapter, second packing kernel,
transpose, zero-fill, unsafe buffer reuse, wrapper-only substitution, global
knob, or blind autotune was introduced. Nothing was pushed; no installed package
or historical worktree was modified.
