# DeepGEMM Launch-Knob Sweep (t6, AC-4/AC-6)

Completes t6 by measuring the DeepGEMM public launch knobs on the preserved seed path (pack every
call via the seed's compiled extension, then `deep_gemm.fp8_gemm_nt` with the knob under test).
Authoritative CUPTI cold-L2 device-kernel median, warmup=3 × rep=30 × repeat=10, idle GPU 0. Global
knob state restored after the sweep (Round 2 uses a `finally` block). `candidate/` unchanged.

Two artifacts, in scope order:
- **Round 1** `artifacts/probes/deep_gemm_knob_sweep.log` — *isolated* controls: `compiled_dims`×PDL
  at defaults (num_sms=148, tc_util=100); then `num_sms`×PDL and `tc_util`×PDL, each at
  `compiled_dims='nk'`.
- **Round 2** `artifacts/probes/deep_gemm_knob_crossproduct.log` — the actual **cross-product**:
  the K-compiled `compiled_dims`{`nk`,`k`,`mk`,`mnk`} × PDL{F,T} × num_sms{74,96,128,148} ×
  tc_util{50,80,100} = **96 rows/shape**, plus the four non-K `compiled_dims` measured at their
  most-favorable knob (measured dominance). 200 rows total.

DeepGEMM 0.1.4 knob availability (introspected): `set_pdl/get_pdl` (default False),
`set_num_sms/get_num_sms` (default 148 = all SMs), `set_tc_util/get_tc_util` (default 100).
`fp8_gemm_nt(compiled_dims='')`; the seed uses `"nk"`. All eight `compiled_dims` are numerically
correct (calc_diff 0.0 both shapes).

## Headline: over the full 200-row cross-product, no config clears 40%

`ANY_CONFIG_CLEARS_40% = False`.

| config | M=16 | M=32 |
|---|---|---|
| best over cross-product (standalone timer) | **32.216 µs / 39.25%** (`mnk`, PDL, num_sms=148, tc_util=50) | **33.129 µs / 38.34%** (`mk`, PDL, num_sms=74, tc_util=80) |
| best gated (run.sh 3-gate median, `variants/best_knob/`) | **32.584 µs / 38.81%** | **33.329 µs / 38.02–38.12%** |
| ceiling (40%) | 31.611 µs | 31.757 µs |
| shortfall at gated best | −0.973 µs | −1.572 µs |

The best-config gate used `variants/best_knob/` set to the per-shape cross-product optima (PDL on;
M=16 `mnk`/num_sms=148/tc_util=50; M=32 `mk`/num_sms=74/tc_util=80), correct (calc_diff 0),
`is_reference_fallback=false`.

## Per-knob effect (from the cross-product)

- **compiled_dims** is the dominant knob. Compiling K (`k`,`nk`,`mk`,`mnk`) lands at ~32.2–33.9 µs;
  NOT compiling K (`''`,`m`,`n`,`mn`) is far worse — measured at their *most-favorable* knob they are
  33.97–34.67 µs (M=16) and 34.66–35.70 µs (M=32), i.e. **+2.36 µs / +2.90 µs above ceiling**. This
  is the measured dominance that justifies restricting the full product to the K-compiled set; the
  best whole-product cell for M=16 is `mnk`, for M=32 is `mk`.
- **set_pdl** = consistently **~0.6–0.7 µs** faster across every cell (removes the pack→GEMM launch
  bubble). Still insufficient.
- **set_num_sms**: small but real and **interacting** with PDL. At M=32 the best is `num_sms=74`
  (33.13 µs at mk+PDL) vs 148 (~33.6 µs) — a ~0.47 µs effect the Round-1 isolated sweep (which fixed
  num_sms at 148) could not see. At M=16 the effect is within ~0.1 µs. This interaction is exactly
  why the cross-product was required, not isolated controls.
- **set_tc_util** {50,80,100}: ≤ ~0.1 µs across the board (memory-bound kernel — tensor-core
  throttle doesn't bind). tc_util=50 marginally best at M=16, 80 at M=32, within noise.

## Interpretation vs the no-go

The knobs tune the **GEMM/launch**, not the pack. The best whole-product cell lowers end-to-end by
~0.9 µs (mostly `compiled_dims` K-compile — already in the seed — plus PDL and, at M=32, num_sms=74),
but the pack kernel's ~2 µs single-kernel floor is untouched, so both shapes still miss 40%. This
**does not affect the residual proof** (`GEMM_floor + irreducible_pack_floor > ceiling`); the best
measured/gated end-to-end (32.58 / 33.33 µs) remains above the 31.611 / 31.757 µs ceilings on both
shapes. The cross-product therefore **confirms** the evidence-backed **no-go on both shapes**; no
better combination exists in the public-knob space. Defaults (num_sms=148, tc_util=100, pdl=False)
restored after the sweep.
