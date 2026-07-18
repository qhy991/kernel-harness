# Candidate DAG / Attempt Ledger — index_k_prefill 70% HBM

Each node is a candidate; edges show what it derived from. Metric = per-label median µs /
HBM% (single-run gate, GPU 2). All nodes correctness PASS (calc_diff=0 pre+post).

```
A0  seed = reference call  deep_gemm.fp8_gemm_nt(f32 scales)          ~100.1µs / 54.0%   [reference, exit 1]
│
├─ A1  + compiled_dims="nk"                                            ~98.9µs / 54.7%    [exit 0, superseded]
│
├─ A2  + compiled_dims="mnk"  (M physically const 65536)              ~98.9µs / 54.7%    [exit 0, superseded]
│   │
│   ├─ A3  + set_pdl(True)                                             ~97.5µs / 55.4%    [exit 0, superseded]
│   │
│   └─ A4  + set_num_sms(132)                                         ~97.6µs / 55.4%    [within noise, rejected]
│
└─ A5  mnk + pdl + per-call scale pre-pack (disable_ue8m0_cast=True)  ~93.2µs / 58.0%    [exit 0, ★BEST correct]
    │   uses get_mn_major_tma_aligned_packed_ue8m0_tensor; w broadcast to 128 rows
    │
    └─ A6 (NEXT ROUND, not yet built) fused ue8m0 pack kernel (Triton/CUDA)
           target ~2-3µs scale-prep → ~76µs / ~72%  [TARGET candidate; thin margin]
           OR evidence-backed no-go if scale-prep cannot reach ≤4.07µs
```

Current best correct candidate promoted to `candidate/candidate.py` = A5.

Rejected/superseded artifacts kept under `variants/`:
- `candidate_nk.py` (A1), `candidate_mnk.py` (A2), `candidate_mnk_pdl.py` (A3),
  `candidate_mnk_sms132.py` (A4), `candidate_prepack.py` (A5, == current candidate).

NCU reports: `docs/ncu/mnk_pdl_M1024.ncu-rep` (A3-path), `docs/ncu/prepack_M1024.ncu-rep`
(A5). Codex NCU analysis: `docs/ncu/task7_codex_analysis.md`.
