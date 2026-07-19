# DeepGEMM Launch-Knob Sweep (t6 completion, AC-4/AC-6)

Completes t6: sweeps **all** DeepGEMM public launch knobs on the preserved seed path (pack every call
via the seed's compiled extension, then `deep_gemm.fp8_gemm_nt` with the knob under test). Authoritative
CUPTI cold-L2 device-kernel median, warmup=3 × rep=30 × repeat=10, idle GPU 0. Global knob state
restored after every block. `candidate/` unchanged. Raw: `artifacts/probes/deep_gemm_knob_sweep.log`;
official best-config gates: `artifacts/final_gates/best_knob_gate{1,2,3}.log`.

DeepGEMM 0.1.4 knob availability (introspected): `set_pdl/get_pdl` (default False),
`set_num_sms/get_num_sms` (default 148 = all SMs), `set_tc_util/get_tc_util` (default 100).
`fp8_gemm_nt(compiled_dims='')`; the candidate uses `"nk"`.

## Headline: no knob combination clears 40% on either shape

`ANY_CONFIG_CLEARS_40% = False`. All eight `compiled_dims` values are numerically correct
(calc_diff 0.0 on both shapes) — none are unsupported.

| config | M=16 (my timer) | M=32 (my timer) |
|---|---|---|
| best measured (sweep) | **32.240 µs / 39.22%** (`mnk`, PDL) | **33.272 µs / 38.18%** (`mk`, PDL) |
| best gated (run.sh 3-gate median) | **32.608 µs / 38.78%** | **33.409 µs / 38.02%** |
| ceiling (40%) | 31.611 µs | 31.757 µs |
| shortfall at best | −0.997 µs | −1.652 µs |

The best-config gate used `variants/best_knob/` (PDL on + per-shape `compiled_dims`: `mnk` for M=16,
`mk` for M=32), correct (calc_diff 0), `is_reference_fallback=false`.

## Per-knob effect (end-to-end, µs)

- **compiled_dims** (biggest knob, at num_sms=148 tc_util=100, PDL off / on):
  | cd | M=16 off/on | M=32 off/on | note |
  |---|---|---|---|
  | `''` | 35.59 / 34.94 | 35.94 / 35.26 | worst (all dims runtime) |
  | `m` | 35.14 / 34.50 | 35.97 / 35.35 | |
  | `n` | 35.50 / 34.93 | 35.90 / 35.20 | |
  | `k` | 33.06 / 32.34 | 34.19 / 33.54 | K-compiled → big jump |
  | `mn` | 34.80 / 34.25 | 35.31 / 34.61 | |
  | `nk` (seed) | 32.99 / 32.32 | 34.07 / 33.42 | near-optimal |
  | `mk` | 33.23 / 32.55 | 33.94 / **33.27** | best for M=32 |
  | `mnk` | 32.86 / **32.24** | 34.02 / 33.38 | best for M=16 |
  Compiling K is what matters (N=6144, K=16384 are the compile-time constants that help codegen);
  the seed's `nk` was already within ~0.1 µs of the best. `''` costs ~2.6 µs vs `nk`.
- **set_pdl**: consistently **~0.6 µs** faster (removes the pack→GEMM launch bubble). Confirmed across
  every config. Still insufficient.
- **set_num_sms** {74, 96, 128, 148} at `nk`: **negligible** (≤ ~0.05 µs); 128 marginally best at
  M=16, 74 marginally best at M=32 — both within noise. The GEMM is memory-bound, so SM count barely
  moves it.
- **set_tc_util** {50, 80, 100} at `nk`: **negligible** (≤ ~0.07 µs) — expected for a memory-bound
  kernel (tensor-core throttle doesn't bind).

## Interpretation vs the no-go

The knobs tune the **GEMM/launch**, not the pack. The best knob combination lowers end-to-end by
~0.9 µs (mostly `compiled_dims` K-compile, already in the seed, + PDL), but the pack kernel's ~2 µs
single-kernel floor is untouched, so both shapes still miss 40%. This **does not affect the residual
proof** (`GEMM_floor + irreducible_pack_floor > ceiling`); it strengthens it — the best measured
end-to-end (32.6 / 33.4 µs gated) remains above the 31.611 / 31.757 µs ceilings. The knob sweep
therefore confirms, rather than overturns, the evidence-backed **no-go on both shapes**.

`num_sms` / `tc_util` restored to defaults (148 / 100) and PDL to False after the sweep.
