# Task 05 evidence index

Task: GLM-5.2 attention `o_proj` prefill, B200, two-SM portfolio.

Promotional bucket: rank-local `M=4096, N=6144, K=16384`, BF16 caller
input, FP8 E4M3 activation and weight, packed int32 UE8M0 K128 scales, and
BF16 output.

Disposition: **no-replacement**. Production remains unmodified stock and
default-off.

Primary records:

- `REPORT.md`: full result, production contract, and terminal rationale.
- `DISPOSITION.json`: machine-readable terminal state.
- `PRIOR_EVIDENCE_AUDIT.md`: Task 00, Task 27, Goal 13, and contract intake.
- `ATTEMPT_LEDGER.md`: bounded route and decision log.
- `SOURCE.md`: source, patch, binary, and cache provenance.
- `EXTERNAL_ACCEPTANCE.md`: exact eight-B200 stock reachability recipe and
  the reason there is no candidate arm for this rejected portfolio.
- `VALIDATION.md`: tests, audits, and artifact integrity.
- `RESULT_AUDIT.json`: strict audit summary for all 20 retained schema-v2
  result documents.
- `FINAL_MANIFEST.json`: repository, environment, source, and binary
  identities.
- `COMPLETION_AUDIT.json`: requirement-by-requirement closure.
- `artifacts/`: 85 retained files, including raw results, four-estimator
  recomputations, correctness cases, compiler logs, PTX, SASS, resources,
  cubins/shared objects, and runtime traces.
- `artifacts/SHA256SUMS`: checksum manifest for every other artifact.
- `SHA256SUMS`: checksum manifest for the complete evidence bundle, including
  `artifacts/SHA256SUMS`.

All CUDA-producing commands ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with caches below
`/home/qinhaiyan/glm52-v2-goal-runs/cache/05-attn_o_prefill`.
