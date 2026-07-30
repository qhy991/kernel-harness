# Task 09 instruction, prior-art, and skill audit

The following governing documents were read completely before task actions:

- `/home/qinhaiyan/glm52-v2-goal-runs/plans/COMMON_RULES_V2.md`;
- `/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/COMMON_RULES.md`;
- `/home/qinhaiyan/glm52-v2-goal-runs/ENVIRONMENT_AUDIT.md`;
- `/home/qinhaiyan/glm52-v2-goal-runs/plans/09_dense_down_prefill.md`.

Named prior campaign evidence was audited read-only:

- Task 07 for stock down ABI, graph behavior, and the decode eager veto;
- Task 08 for the same-head standalone shared-expert route, packed-scale
  semantics, eager prefill mode, TP8 metadata, and staged no-replacement rule;
- Task 02 for the successful M4096 fixed-N/K precedent and exact two-SM
  CUTLASS final-binary method;
- Task 30 only for grouped-W2 containing-region fairness and negative-evidence
  policy. Its PSUM/grouped performance was not imported.

`python3 testbench/bin/brief.py moe_down_proj_prefill` was run before kernel
changes. It found no reproducible recipe for this serving-native standalone
bucket; the generated GLM52 harness task is grouped E8/EP32 and was not
relabeled.

KernelWiki pages `kernel-fp8-block-scale-gemm`, `hw-tcgen05-mma`,
`doc-cutlass-clc`, `pr-vllm-27284`, and `pr-cutlass-2946` shaped route
selection: direct packed UE8M0 consumption, two-CTA group-2 TMEM ownership,
TMA/mbarrier/CLC scheduling, fixed `2x1x1` cluster, and a bounded CUTLASS 4.2.1
portfolio.

The CUDA PTX/SASS optimization workflow set the artifact identity, experiment
cards, exact-cubin disassembly, resource/spill checks, graph geometry, and fair
latency decision. PTX is treated as compiler intent; measured-cubin SASS is
executed truth; paired containing-region latency—not instruction presence—is
the promotion criterion.

No NCU capture was made because the plan reserves refinement for a candidate
within 3% of stock or a concrete tractable limiter. Neither condition occurred.
