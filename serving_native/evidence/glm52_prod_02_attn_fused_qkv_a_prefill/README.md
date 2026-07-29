# GLM-5.2 Task 02 evidence

Task 02 optimizes only the production-packed fused-QKV-A prefill bucket
`M=4096, N=2624, K=6144` on B200. Its terminal disposition is
`external-acceptance-candidate`: every locally runnable gate passed, while the
checkpoint-backed eight-B200 TP8/DP8/EP8 gate is unavailable on this host.

- `PRE_GPU_AUDIT.md` freezes the route, ABI, execution mode, topology,
  denominator, environment, and same-source requirements.
- `ATTEMPT_LEDGER.md` records A0, A1, A2, A3, B1, B2, integration revisions,
  negative evidence, and rollback decisions.
- `FINAL_RESULT.md` contains the clean, audited final result and terminal
  disposition.
- `EXTERNAL_ACCEPTANCE.md` contains the exact future checkpoint/eight-GPU
  commands and promotion gates.
- `EVIDENCE_MANIFEST.md` explains provenance and raw-artifact retention.
- `RAW_SHA256SUMS` authenticates the raw task-local evidence.

Production remains unchanged unless
`SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK=1` is explicitly set. No
artifact in this directory authorizes enabling that flag by default.
