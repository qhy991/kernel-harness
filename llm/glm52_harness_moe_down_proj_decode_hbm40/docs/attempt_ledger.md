# Attempt Ledger / DAG — moe_down_proj_decode 40% HBM

Each attempt: hypothesis → code delta → expected bottleneck → run validity → per-shape
latency + HBM% → correctness → decision. Best correct candidate is preserved throughout.

Root cause (NCU-grounded): the reference `fp8_m_grouped_gemm_nt_masked` runs a per-call
scale-transform + grouped-SF-layout kernel chain (~30 µs at M=16) ahead of a matmul that
already hits ~57% DRAM. Eliminating that overhead is the whole game.

---

### A0 — Baseline (seed == reference)
- Hypothesis: reproduce ~27% baseline for a trustworthy denominator.
- Delta: none (seed candidate).
- Validity: GPU 0 idle, clean.
- Result: M16 47.02 µs / 27.26%, M32 47.20 µs / 27.64%. calc_diff=0.
- Decision: baseline locked. → A1.

### A1 — NCU characterization of reference
- Hypothesis: is 27% a matmul-efficiency limit or a scheduling/overhead limit?
- Delta: NCU on the masked GEMM (cudaProfilerStart/Stop scope), **both shapes**.
- Result: matmul `sm100_fp8_fp4_gemm_1d1d_impl` = 24.29 µs @ 57.41% DRAM (M16) / 24.22 µs @ 57.78%
  DRAM (M32), ~107 MB; plus ~30 µs of per-call scale-transform + arange/div_floor/scatter_gather
  layout kernels on both shapes. Raw: `docs/raw/ncu_ref_m16_gemm.txt`, `docs/raw/ncu_ref_m32_gemm.txt`.
- Decision: overhead-limited on both shapes. Target = remove the per-call transform. → A2.

### A2 — f32 scales + disable_ue8m0_cast=True
- Hypothesis: skip internal transform by disabling the cast on the existing f32 scales.
- Result: REJECTED — `gemm.hpp:295 Unsupported scaling factor types` (f32 not accepted when
  the cast is disabled; packed int32 ue8m0 required). → A3.

### A3 — GEMM-only with pre-packed scales (transform outside timing)
- Hypothesis: measure the matmul in isolation once scales are packed.
- Delta: `transform_sf_into_required_layout` once (untimed), then GEMM disable_ue8m0_cast=True.
- Result: 28.30 µs (M16) / 28.42 µs (M32), calc_diff=0 → ≈45% HBM. Proves the matmul path
  can clear 40% if packing is cheap. But transform **inside** timing = 47 µs (no win).
- Decision: need a cheap in-call pack. → A4.

### A4 — Cheap pack via get_mn_major…packed_ue8m0 (+ weight-scale row expansion)
- Hypothesis: the compact `get_mn_major_tma_aligned_packed_ue8m0_tensor` (1 kernel) is cheaper
  than the full transform. Weight SF must be expanded 128× (kernel needs per-N-row SF).
- Delta: PACK(x_scale) + PACK(w_scale.repeat_interleave(128)) + GEMM disable_ue8m0_cast=True.
- Result: 39.5 / 39.4 µs, calc_diff=0, ~33% HBM. Correct but 3 launch-bound kernels (~11 µs).
- Decision: too many launches; fuse. → A5. (Compact (E,48,4) weight SF rejected under all
  recipe/recipe_b variants — kernel requires the expanded (E,6144,4) layout.)

### A5 — Custom fused Triton pack (byte-exact to PACK)
- Hypothesis: one fused kernel producing the exact mn-major int32 layout cuts pack to ~launch.
- Delta: verified the pack formula `((f32_bits>>23)&0xFF)` packed 4:1, mn-major strides
  (xs (E,128,4) stride (512,1,128); ws (E,6144,4) stride (24576,1,6144)) — `torch.equal` to PACK.
  Iterated: 2 separate kernels (33.1/33.5) → 1 fused grid E×K4 (32.9/32.3) → **fused grid
  E×K4×NB with x folded into b==0 programs (2.8 µs pack)**.
- Result (exploration, CUPTI): **M16 31.34 µs / 40.9%, M32 30.58 µs / 42.7%** — both UNDER ceiling.
- Decision: ADOPT as `candidate/candidate.py`. → A6.

### A6 — Harness gate, candidate v1
- Result: REJECTED (compile) — Triton variable `f` shadowed (scalar in w-loop, vector in x-loop).
- Fix: renamed x-loop vars to `fx`/`jx`. → A7.

### A7 — Harness gate, candidate v2 (adopted, best-correct)
- Validity: PROVISIONAL — resident 21 GB process on GPU 0 just prior; harness flagged timing
  instability (M16 spread 3.10×). Median clean.
- Result: M16 31.30 µs / 40.94% / reward 0.4094 / 1.501× WIN; M32 31.33 µs / 41.64% /
  reward 0.4164 / 1.503× WIN. calc_diff=0 both; 2/2 WIN, gate MET.
- Decision: correctness + statelessness confirmed; **preserve as best-correct**. → A8.

### A8 — Candidate NCU + authoritative confirmation + adversarial review
- Candidate NCU (**both shapes**): only 2 kernels — `_pack_ue8m0_scales` (~5 µs NCU, ~0.25% DRAM) +
  `sm100_fp8_fp4_gemm_1d1d_impl` (M16 24.2–24.7 µs @ 56–58% DRAM; M32 24.3–24.6 µs @ 56.8–57.4% DRAM;
  ~107 MB). Overhead chain gone on both. Confirms genuine result (AC-4.1): 3275/3325 GB/s ≪ 8 TB/s
  peak, rewards 0.409/0.416 < 1.0. Raw: `docs/raw/ncu_cand_m16.txt`, `docs/raw/ncu_cand_m32.txt`.
- Authoritative: 3 interference-free runs, GPU 0 exclusively idle verified before/after each.
  Per-shape median **M16 31.31 µs / 40.93%, M32 31.39 µs / 41.56%** — both ≥40%, within ceilings.
  All individual runs clear 40% (M16 min 40.87%).
- Adversarial review (Codex gpt-5.5:xhigh, `docs/raw/codex_review.md`): **no correctness or
  reward-hack defect**; repack genuinely lossless; win genuine; verdict "valid win, accept."
  Caveat: `_packable()` is a shape/dtype guard (fine for the frozen use_ue8m0 contract).
- Decision: **TARGET MET**. No escalation to owned Triton/CUDA needed (A-tier ladder stops at A8;
  the matmul is already at 57% DRAM, so an owned GEMM would chase a non-bottleneck).

---

## Preserved best-correct candidate
`candidate/candidate.py` — TARGET MET: both shapes ≥40% HBM by per-shape median of 3
interference-free authoritative runs, correct (calc_diff=0), stateless, NCU-grounded,
harness untouched.
