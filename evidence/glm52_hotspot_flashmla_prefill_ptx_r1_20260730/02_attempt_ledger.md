# flashmla_prefill_ptx_r1 — attempt ledger

Two material identities were built, the plan's maximum. Both are ports of
existing decode translation units onto the prefill host API; no new mechanism
was invented. A third build, `identity`, is a control and is never promotable.

All ratios are stock/candidate, min–max over **all four estimators** (pooled,
order-balanced `sqrt(AB·BA)`, AB median, BA median) across three independent
alternating series of 50 CUDA-graph AB/BA pairs.

---

## Control — `identity`

* **Source:** `csrc/glm52_hotspot/v32_prefill_identity.cu` — byte-for-byte the
  upstream V32 template, only the compiled global is renamed.
* **Purpose:** (a) same-binary null; (b) the *second denominator* the campaign
  requires, because the provider preallocates `out`/`lse`/`o_accum`/`lse_accum`
  while installed stock allocates per call — a candidate/stock ratio alone
  cannot separate a kernel win from an allocation artifact.
* **Binary:** REG 168, STACK 0, LOCAL 0, 0 spills, 4096 static instructions,
  LDG 28, F2FP 400, UTMALDG 57, BAR 21.
* **Measured:** same-binary null **0.9991–1.0015**; identity/stock
  **0.9786–0.9914** across M1024/2048/4096.
* **Reading:** the provider path *costs* ~1–2%, so every candidate/stock number
  below is measured against a denominator that flatters stock, not the candidate.

---

## Identity 1 — `p1_consumer_scale` (port of the accepted decode P1) — **NOT SELECTED**

* **Source:** `csrc/glm52_hotspot/v32_prefill_p1_consumer_scale.cu`.
* **Hypothesis (plan §1):** the accepted decode P1 is ABI-compatible with
  prefill, so retarget it. Mechanism: derive each scattered FP32 scale address
  from the already-published TMA coordinate and gather it in the 128-thread
  dequant consumer *before* it waits on raw-NoPE arrival, so the scattered
  latency overlaps the gather instead of preceding it.
* **Predicted binary effect:** two scattered scale loads move off the index warp
  into the consumer (decode ledger: LDG 12→14), registers/barriers unchanged.
* **Delivered binary:** REG 168, STACK 0, LOCAL 0, 0 spills, **3368** static
  instructions, **LDG 14**, F2FP 272, STS 115 — *identical to the decode
  campaign's recorded P1 build*, which cross-validates the port.
* **Correctness:** bit-exact vs stock on `out` and `lse`, eager and under graph
  replay, over 8 adversarial index patterns × 3 M.
* **Measured graph leaf vs stock:** 1.0243–1.0283 (M1024), 1.0493–1.0531
  (M2048), 1.0714–1.0779 (M4096). Region at M4096 1.0720–1.0740.
* **Decision: rejected in favour of Identity 2.** The four-arm ablation
  (`mechanism_ablation.json`) shows `p1/b3_b5` = **0.9786–0.9819 (M1024),
  0.9794–0.9805 (M2048), 0.9783–0.9802 (M4096)** against a ±0.15% null — the
  relocation is a consistent ~2% *regression* at every prefill M. Device chain
  agrees: main 1598.34 µs (P1) vs 1564.47 µs (Identity 2) at M=4096.
* **Why it inverts:** the kernel is a persistent 148-CTA grid whose per-CTA work
  scales with batch. At decode M16 each CTA sweeps ~4 KV blocks, so the pipeline
  never reaches steady state and the exposed scattered round trip on the index
  warp dominates — relocating it wins. At prefill M4096 each CTA sweeps ~900
  blocks; the round trip is already pipelined behind the two-buffer topology, so
  relocating it only adds work to the throughput-critical 128-thread dequant
  warpgroup.

---

## Identity 2 — `b3_b5_native_exact` — **SELECTED**

* **Source:** `csrc/glm52_hotspot/v32_prefill_b3_b5_native_exact.cu`.
* **What it is:** the decode campaign's `b3_b5` composite — direct packed
  `cvt.rn.bf16x2.e4m3x2` FP8→BF16 conversion (B3) plus the exact
  V32 / top-k-2048 / page-64 / no-extra-KV / no-sink compile-time specialization
  (B5) — **without** P1's scale-gather relocation.
* **Decode status: rejected.** At decode it delivered its instruction reduction
  and still measured ~1.00–1.06 on graph lanes, failing the floor, because
  decode is latency- not throughput-bound.
* **Delivered binary:** REG 168, STACK 0, LOCAL 0, 0 spills, **3336** static
  instructions (−760 vs upstream), **LDG 12** (−16), **F2FP 272** (−128),
  UTMALDG 57 and LDS 83 unchanged, BAR 21 unchanged — identical to the decode
  campaign's recorded `b3_b5` build.
* **Correctness:** bit-exact vs stock on `out` and `lse`, eager and under graph
  replay, over 8 adversarial index patterns (`causal_local`, `random`,
  `duplicated`, `sorted_desc`, `neg_one_sentinels`, `all_invalid`,
  `pool_tail_slots`, `boundary_page`) × 3 M. Inputs proven immutable; graph
  replay proven live (post-capture Q mutation changes the result).
* **Measured — see `03_results.md`.** Graph leaf 1.0450–1.0975 and graph region
  1.0481–1.0976 across the three locked M, every estimator, every series.
* **Why it wins at prefill:** with ~900 block-iterations per CTA in steady
  state, the binding limit is issue pressure in the dequant/exp warpgroups, not
  an exposed round trip. Removing 760 static instructions — 128 of them F2FP
  conversions on the per-block critical path — directly shortens every one of
  those iterations, at unchanged registers, barriers, shared footprint, gather
  count and TMA topology.

---

## Deliberately not attempted

* **`combine_c2` / any combine-side change.** The prefill combine is 34.7 µs of
  a 1760 µs chain (2.0%). Even a combine that vanished entirely could not reach
  the floor. The decode r4 chain arithmetic already closed combine occupancy
  tuning at decode ratios; at prefill the ratio is 50× less favourable.
* **A new prefill-specific PTX/SASS identity (plan hypothesis 2).** Its stated
  precondition is "only if (1) is region-limited with clear headroom". It is
  not: region (1.0947–1.0976) tracks leaf (1.0892–1.0975) at M4096, so the
  region is not diluting the leaf win and there is nothing for a third identity
  to rescue. The second identity was spent on the ablation that changed the
  selection instead, which was worth more.
* **Re-opening closed decode dead ends** (P2 conflict-free dequant mapping, P3
  inline-PTX scheduling, the 2-SM rewrite, `r3a_coord_prefetch`,
  tail/partition repartitioning). None was reopened; the plan permits it only
  if a prefill-specific NCU shows a distinct bottleneck, and no NCU capture was
  needed because the four-arm ablation already isolated the mechanism.
* **NCU.** Not invoked. The plan restricts it to one concrete survivor question;
  the ablation plus the device-chain kernel timings answered the only such
  question (which mechanism carries the prefill win) without it.
* **TRT-LLM `dsa_prefill` tactics.** Out of scope by the plan and by goal-03's
  disposition; that negative covers the FlashInfer trtllm-gen path only and was
  not reopened.

## Out-of-contract probe

`out_of_contract_probe.json`: the FlashMLA docstring lists "numbers >=
total_seq_len_kv" as an invalid-index marker, but expressing it as a large
sentinel (`1<<30`) overflows the kernel's int32 TMA coordinate arithmetic
(`coord * 656`) and faults **stock itself**, in its own process with no
candidate loaded. It is therefore an upstream contract property, not a
candidate limitation, and is excluded from the adversarial set; the documented
`-1` marker and every in-pool slot are exercised instead.
