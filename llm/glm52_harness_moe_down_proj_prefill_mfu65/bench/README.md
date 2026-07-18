# bench/ — per-shape DeepGEMM knob sweep (RANKING ONLY)

`sweep.py` ranks the caller-visible DeepGEMM levers (`set_pdl`, `set_num_sms`, `set_tc_util`,
`compiled_dims`) for the masked FP8 grouped GEMM by cold-L2 device-kernel time, so the candidate can
pick the fastest lossless config per shape. `sweep_report.json` / `sweep.log` are its output.

## Read these caveats before reusing the numbers

The sweep is a **ranking tool, not an authoritative measurement**. Its numbers are NOT the campaign's
reported figures. Two fields in `sweep_report.json` are intentionally not comparable to the harness:

1. **`mfu` is isolated-GEMM-body MFU and runs OPTIMISTIC.** `sweep.py` times only the
   `sm100_fp8_fp4_gemm_1d1d_impl` kernel via `bench_kineto`, excluding the internal scale
   transpose/pack (`transpose_and_pack_fp32_into_ue8m0`, ~3.7 us/call) and any surrounding launch/
   dispatch cost that the harness's full-call CUPTI timing includes. It is also warm relative to the
   harness's cold-L2 first-sample behavior. Consequently the sweep `mfu` (e.g. ~59-63% at the larger
   shapes) sits **above** the authoritative harness MFU (48.5 / 56.0 / 58.0%). Use the sweep `mfu` only
   to compare knob combos *against each other* (the `vs_base` column), never as the reported MFU.

2. **`calc_diff` is a full-padded-tensor artifact (shows `nan`).** The sweep compares the entire
   `[E, expected_m, N]` buffer, including the NaN-poisoned invalid rows beyond `masked_m[e]`, so its
   `calc_diff` is `nan` by construction. This does NOT indicate a correctness problem: every knob combo
   issues the identical `deep_gemm.fp8_m_grouped_gemm_nt_masked` call (the knobs change scheduling, not
   math), and correctness is authoritatively checked by the harness, which compares only the valid rows
   `out[e, :masked_m[e]]` and reported `calc_diff=0.0` for the chosen candidate on every shape.

## Where the authoritative numbers live

- **Reported MFU / latency / win-verdict:** `docs/evidence/three_run_confirmation.md` and the harness run
  logs `docs/evidence/candidate_v1_run.log`, `candidate_v1_confirm_run{2,3}.log` (CUPTI cold-L2,
  warmup=3 repeat=10 iters=30, seed=0, idle GPU 1).
- **Correctness:** the harness FlashMLA 3-layer check (`calc_diff <= 5e-6`) in those same logs.
- **Terminal verdict:** `docs/results.md`.
- **Kernel-body limiter (why 65% is unreachable):** `docs/ncu/ncu_analysis.md`.
