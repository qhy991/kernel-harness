# `moe_up_proj_decode_r2` — CPU-only environment, source, ABI and negative-evidence audit

Everything here was established before any GPU lease was used for a candidate
measurement, and before the DeepGEMM source was changed.

## 1. What this task actually optimizes

Production GLM-5.2 has **no separate up projection**. SGLang executes gate and
up as one fused `N=4096` masked grouped GEMM, so `moe_up_proj` and
`moe_gate_proj` both resolve to the same call:

```
DeepEP low-latency dispatch
  -> [W13]  grouped_gemm_nt_f8f8bf16_masked          <- the only thing this task may change
  -> stock SwiGLU + packed FP8 quant
  -> stock W2
  -> DeepEP combine
```

Two historical `N=2048` GEMMs are an interface mismatch and are not measured.
The `moe_gate_proj_decode_r2` sibling track owns "region headroom / schedule";
this track owns the **N-half / epilogue / SF path** family and uses distinct
variant names and a distinct kernel-symbol suffix.

## 2. Frozen ABI (unchanged, re-read from source)

| Tensor / metadata | Contract |
|---|---|
| experts / slab | E32 / 1024 rows per expert |
| GEMM | K6144, N4096 |
| A | FP8 E4M3 `[32,1024,6144]`, stride `[6291456,6144,1]` |
| A scale | packed int32 UE8M0 `[32,1024,12]`, stride `[12288,1,1024]` |
| B | FP8 E4M3 `[32,4096,6144]`, stride `[25165824,6144,1]` |
| B scale | packed int32 UE8M0 `[32,4096,12]`, stride `[49152,1,4096]` |
| C | caller-owned contiguous BF16 `[32,1024,4096]` |
| mask | device-resident int32 `[32]`, no host read |
| expected-M | 4 and 5 at M16; 8 and 9 at M32 |
| recipe / overlap | production recipe (`None`), no TBO argument |
| dispatch | `compiled_dims="nk"`, `disable_ue8m0_cast=True`, PDL on, 148 SMs, `tc_util` 100 |

The provider is API v1: `moe_w13(*, lhs, rhs, out, masked_m, expected_m)`
mutates the caller-owned slab, returns exactly `None`, launches once on the
caller's current stream, and is graph-capturable.

## 3. Environment

| Item | Value |
|---|---|
| GPUs | 4 × NVIDIA B200, `sm_100`, 148 SMs |
| memory clock / bus | 3996 MHz / 7680 bit → **7.6723 TB/s** theoretical peak |
| CUDA | 13.2, `nvcc` V13.2.78 |
| PyTorch / Triton / Python | 2.11.0+cu130 / 3.6.0 / 3.12.13 |
| Nsight Compute / Systems | 2026.1.1.0 / 2025.6.3 |
| CUTLASS / fmt | `f3fde58` (v4.2.1) / `553ec11` |
| DeepGEMM base | `731e7c7a97d269e4b9f482ea18d0e709a948f293` |

The derived peak matters: NCU's `pct_of_peak_sustained_elapsed` for the
standing candidate is 83.918% at 6.436 TB/s, and 6.436 / 0.83918 = 7.669 TB/s,
which matches the device-derived 7.6723 TB/s. Every probe percentage in this
task is therefore on the same scale as the inherited NCU number.

No installed package was modified; `sgl_deep_gemm` is not even importable from
the active environment, so both arms come from task-local builds only.

## 4. Source identity

| Repository | Base | This task |
|---|---|---|
| Kernel-Harness | `a7d1f26` | `1ac54c3` |
| SGLang | `a68cc538a` | `f003c8323` |
| DeepGEMM | `731e7c7` (upstream base) / `257d714` (branch) | `080bf93` |

This branch is **not** the round-1 W13 lineage. It carries the scoped MoE W2
BM16 candidate, so the round-1 W13 named-entry commits (`153628a`, `c8a842d`,
`87e0359`) were cherry-picked on top and hand-merged; the rejected round-2
SF-relay-bypass (`e29df03`) was deliberately not taken. Both mechanisms coexist
and are mutually exclusive by shape (W2 asserts `n=6144,k=2048`; W13 asserts
`n=4096,k=6144`).

Because the tree differs from round 1's, every pinned identity was re-derived,
not inherited:

```
candidate_commit            080bf93e64f7a846b64ad53a2ef92f31661f9e34
candidate_diff_sha256       9f14a97bb53c6269da6c0f2d25490df550ca36e2a0d83feddfbce3fd9e23679d
candidate_diff_bytes        137200
candidate_source_tree_sha256 e744a91d78bcdc61ea9cc21283173b81f9ed97b032aaeb6b1a1e2d2a2daabf9c
stock_source_tree_sha256    917592ab68ea0608c9be33208c2c609bc7f20bd9b1603f32743dd0d1ae03d0ed
```

The materialization was reproduced twice and is byte-identical. The stock tree
hash **matches round 1's pinned value exactly**, which independently confirms
the base tree and both submodules are unchanged from the lineage that validated
the standing candidate.

Identity is pinned in three independent places — `w13_runtime.py`,
`audit_result.py`, and the SGLang provider's `DEFAULT_SOURCE_IDENTITY`. All
three were updated together and are cross-checked by
`test_w13_up_l2ep_contract.py` on CPU, because any one left stale fails closed
only after a GPU lease has already been spent.

## 5. Negative-evidence audit — what must not be re-run

Read in full from the `moe-w13-decode` worktree (read-only evidence):
round-1 `final_report.md` / `attempt_ledger.md`, round-2 `final_report.md` /
`attempt_ledger.md` / `profile/w13-bm16-r2-survivor-em4-20260730/`, and v2 Task
24's ledger.

| Closed by | Route |
|---|---|
| round 2, measurement | epilogue / TMEM store reduction — writes are 0.85% of traffic and the store path is at its instruction floor (`effective_m` is unconditionally `BLOCK_M`, so 4 `LDTM.16` + 2 `STSM` + 2 `UTMASTG` per block) |
| round 2, generated binary | mbarrier arrival-count reduction — the 32-lane arrive is already one warp-aggregate SASS instruction; the whole kernel has 9 arrives |
| round 2, precondition unmet | terminal cluster-sync refactor — 3 `UCGABAR` pairs, each once per launch |
| round 2, `synccheck` | SF-relay bypass — the relay is the cross-CTA data-readiness handshake a `cta_group::2` UMMA requires; bypassing it is a missing wait |
| round 2, measurement | BM32 rescue — BM32 strictly increases bytes in a byte-bound kernel |
| rounds 0 and 1 | 1-SM vs 2-SM — settled twice (BM32 1-SM min estimator 1.0269; BM16 1-SM max 1.0291) |
| rounds 0 and 19 | CLC / persistent-scheduler rewrite — 148 CTAs on 148 SMs, one wave, no tail underfill |
| goal 18 | scale-path changes — DeepEP already supplies packed int32 UE8M0; there is no separate scale kernel to remove |
| goal 19 | separate gate/up projection — production is one fused call |

Round 2's forward-looking note left exactly three untried directions:
**BLOCK_K above 128**, weight reuse across more than one m-block per expert,
and a fusion that avoids re-reading the weights. The last two leave this task's
frozen ABI. The first is tested and closed in
`profile/w13-up-r2-dram-ceiling/REPORT.md` (U-H1).

The plan's own suggested families are largely pre-closed by that table:
**epilogue** is round-2 H1 and **SF path** is round-2 H2b plus goal 18.
**N-half** had no prior evidence anywhere — an exhaustive search of every W13
evidence directory returns zero hits — but the probes in §6 show why no N-side
tile or scheduling change can pay either: the kernel is not tile-limited.

## 6. What the probes establish (detail in `profile/w13-up-r2-dram-ceiling/`)

1. Read traffic is **0.05%** above the true irreducible minimum once B-scales
   and activations are counted (814,768,128 B minimum vs 815,190,016 measured),
   tighter than round 2's weights-only 1.2%. Bytes are done.
2. Burst granularity is worth **≤1 point** at matched memory-level parallelism —
   U-H1 closed without spending an identity.
3. The operator's own address stream sustains **88.15%** of peak read-only, and
   **83.93%** once its own 4.19 MB epilogue write stream is added — against the
   real kernel's **83.918%**, a 0.014-point match.
4. Therefore the standing BM16 two-SM candidate is at the machine limit for its
   own traffic, and the entire residual is HBM read/write turnaround caused by
   writing the result.
5. The one lever that moves that residual is L2 eviction priority on the store
   stream: **1.0315x** in the probe, with the directional control behaving as
   the mechanism predicts.

## 7. Suite status at audit time

* `serving_native/selftest.py` — 56 fixed workloads, pass.
* `serving_native/test_w13_up_l2ep_contract.py` — 12/12 pass.
* `serving_native/test_contract_v2.py` — 59 passed, 3 failed. The three are
  pre-existing `test_w2_candidate_*` failures on a missing
  `sglang/third_party/deepgemm_w2_bm16/` in this worktree; they reproduce on
  this branch's commit before any W13 change and are unrelated to W13.
* `validate_w13.py` and `test_w13_graph_contract.py` were **not** carried from
  the round-1 lineage: both import a masked-validation API this lineage's
  runner replaced, so they cannot run here.
