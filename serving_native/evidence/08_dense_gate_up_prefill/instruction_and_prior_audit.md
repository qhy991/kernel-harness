# Task 08 instruction, prior-art and skill audit

The following governing documents were read in full before source changes:

- `/home/qinhaiyan/glm52-v2-goal-runs/plans/08_dense_gate_up_prefill.md`;
- `/home/qinhaiyan/glm52-v2-goal-runs/plans/COMMON_RULES_V2.md`;
- `/home/qinhaiyan/glm52-v2-goal-runs/ENVIRONMENT_AUDIT.md`;
- `/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/COMMON_RULES.md`.

Named prior evidence was read before implementation:

- Task 06:
  `serving_native/evidence/06_dense_gate_up_decode/final_report.md`,
  `correctness_matrix_final.json`, `reachability_and_contract.md`,
  `attempt_ledger.md`, `build_and_binary.md`, `performance.md`,
  `source_manifest.md`, and `terminal_summary.json`;
- Task 02:
  `/home/qinhaiyan/glm52-v2-goal-runs/worktrees/02-attn-fused-qkv-a-prefill/kernel-harness/serving_native/evidence/glm52_prod_02_attn_fused_qkv_a_prefill/FINAL_RESULT.md`,
  `ATTEMPT_LEDGER.md`, `EVIDENCE_MANIFEST.md`, and
  `EXTERNAL_ACCEPTANCE.md`;
- Task 05:
  `/home/qinhaiyan/glm52-v2-goal-runs/worktrees/05-attn-o-prefill/kernel-harness/serving_native/evidence/glm52_prod_05_attn_o_prefill_2sm/REPORT.md`,
  `VALIDATION.md`, `SOURCE.md`, `PRIOR_EVIDENCE_AUDIT.md`,
  `RESULT_AUDIT.json`, and `FINAL_MANIFEST.json`;
- Task 29:
  `/home/qinhaiyan/glm52-v2-goal-runs/worktrees/29-moe-swiglu-quant-prefill/kernel-harness/serving_native/evidence/29_moe_swiglu_quant_prefill/final_report.md`,
  `reachability_and_contract.md`, `graph_overlap_gate.md`,
  `binary_resource_audit.md`, `formal_evidence_audit.json`, and
  `external_tp8_commands.md`.

Transferred constraints, not historical performance claims:

- Task 06 fixed gate/up row order and exact stock SwiGLU/BF16 semantics.
- Task 02 showed that fixed N/K can matter at M4096 and established the
  two-SM CUTLASS packed-scale/final-binary proof pattern.
- Task 05 showed that genuine two-SM CUTLASS feasibility does not imply a
  DeepGEMM prefill win and that slow leaf routes stop before refinements.
- Task 29 supplied containing-region fairness and staged graph/overlap rules;
  its FP8 activation/quantization output boundary was not imported into this
  BF16-SwiGLU task.

KernelWiki was used for Blackwell two-SM cooperative `tcgen05`/TMEM ownership,
TMA/mbarrier/CLC scheduling, CUTLASS block-scaled GEMM, DeepGEMM persistent
scheduling, and gated epilogue design. The CUDA/PTX/SASS optimization workflow
set the exact build identity, final-binary disassembly, resource, live cluster,
and same-process timing requirements.

NCU was reserved for a concrete question. The final candidates regress by
roughly 25–57% at mandatory boundaries while their intended binary mechanism
is already proven, so no bounded refinement became eligible and NCU was not
invoked.
