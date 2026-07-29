# Task 04 evidence index

Task: GLM-5.2 attention `q_b_proj` prefill, B200, two-SM portfolio.

Promotional bucket: `M=4096, N=16384, K=2048`, FP8 E4M3 activation and
weight, packed int32 UE8M0 K128 scales, BF16 output.

Disposition: **no-replacement**. Production remains stock and default-off.

Primary records:

- `REPORT.md`: human-readable result and rationale.
- `DISPOSITION.json`: machine-readable terminal state.
- `ATTEMPT_LEDGER.md`: append-only route and decision log.
- `SOURCE.md`: source, binary, cache, and build provenance.
- `VALIDATION.md`: test and audit outcomes.
- `FINAL_MANIFEST.json`: environment, repository, source, binary, and cache
  identities captured on a wrapper-leased B200.
- `RESULT_AUDIT.json`: serving-native schema-v2 result audit.
- `dispatch_contract.json`: default-off, exact-armed, unsupported fallback,
  post-selection failure, and raw graph-node proof.
- `a0_leaf_identity_20260729a/`: two-process stock reachability, ABI,
  reproducibility, JIT source, cubin, and topology.
- `a0_boundaries_20260729/`: 3x50 identity controls at all eager and graph
  boundaries.
- `a1_deepgemm_20260729/`: dynamic/NK/MNK current-source DeepGEMM results,
  direct comparisons, boundary measurements, and disassembly.
- `b1_cutlass_20260729/`: adversarial correctness, graph geometry, all three
  3x50 leaf runs, PTX/SASS/cubin/resources, and terminal stop audit.
- `knowledge_entry.json`: the source document installed into the append-only
  knowledge base.

All CUDA-producing commands used
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` and Task 04-local
caches. `SHA256SUMS` binds the final bundle.
