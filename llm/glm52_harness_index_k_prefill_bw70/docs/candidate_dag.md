# Candidate DAG / Attempt Ledger — index_k_prefill 70% HBM

Each node is a candidate; edges show what it derived from. Metric = per-label µs / HBM%
(gate, GPU 2). All nodes correctness PASS (calc_diff=0 pre+post). Target: ≤77.29µs / ≥70%.

```
A0  seed = reference call  deep_gemm.fp8_gemm_nt(f32 scales)          ~100.1µs / 54.0%   [reference, exit 1]
│
├─ A1  + compiled_dims="nk"                                            ~98.9µs / 54.7%    [exit 0, superseded]
├─ A2  + compiled_dims="mnk"  (M physically const 65536)              ~98.9µs / 54.7%    [exit 0, superseded]
│   ├─ A3  + set_pdl(True)                                             ~97.5µs / 55.4%    [exit 0, superseded]
│   └─ A4  + set_num_sms(132)                                         ~97.6µs / 55.4%    [within noise, rejected]
│
├─ A5  mnk + pdl + scale pre-pack via helper (disable_ue8m0_cast)     ~93.1µs / 58.0%    [exit 0, superseded]
│      get_mn_major_tma_aligned_packed_ue8m0_tensor; w broadcast to 128 rows
│
└─ A6  mnk + pdl + num_sms=128 + FUSED Triton UE8M0 pack kernel       ~84.1µs / 64.4%    [exit 0, ★BEST correct]
       byte-identical packed layout (calc_diff=0); pack ~3µs live contribution
       │  v1 (1D grid, BLOCK_M=1024): 108µs (6% occ) -> rejected
       │  v2 (2D grid, BLOCK_M=512):  85µs -> + num_sms=128 -> 84.1µs
       │
       └─ WALL: GEMM-only floor (scales prepacked, 0 scale-prep in timed window)
              = 80.19µs / 67.5% (best over compiled_dims/pdl/num_sms).
              80.19µs > 77.29µs  =>  TARGET UNREACHABLE via scale optimization.
              Only path left: custom SM100 GEMM beating DeepGEMM (out of scope / no-go).
```

Best correct candidate promoted to `candidate/candidate.py` = A6. **Final verdict:
TARGET NOT MET (evidence-backed no-go); best candidate preserved.**

Rejected/superseded artifacts under `variants/`:
`candidate_{nk,mnk,mnk_pdl,mnk_sms132,prepack,fusedpack}.py`, `measure.py`.

NCU reports (on disk, gitignored): `docs/ncu/{mnk_pdl_M1024, prepack_M1024,
fusedpack_v1_M1024, fusedpack_v2_M1024}.ncu-rep`. Codex NCU analysis:
`docs/ncu/task7_codex_analysis.md`. Standalone decomposition scripts recorded in
`docs/run_log.md`.
