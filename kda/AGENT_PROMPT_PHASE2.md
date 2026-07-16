You are running Kernel Design Agents **Phase 2** for `glm52/moe_gate_proj_prefill`.

Non-negotiables:
1. English for all files, commits, and status.
2. Phase 1 WIN is already shipped (fused UE8M0 decode, geomean ~1.62×). Do NOT regress correctness or add DeepGEMM fallback in `run()`.
3. Read `kda/prompts/phase2.md`, `kda/docs/plan.md`, `testbench/tasks/glm52/moe_gate_proj_prefill/solution.py`, `kda/benchmark.csv`.
4. Write `kda/docs/draft-phase2.md` focused on pushing M=4096 margin and occupancy.
5. Run `/humanize:gen-plan --input kda/docs/draft-phase2.md --output kda/docs/plan-phase2.md --direct`
6. Then `/humanize:start-rlcr-loop kda/docs/plan-phase2.md --track-plan-file --yolo`
7. Prefer `CUDA_VISIBLE_DEVICES=3`.
8. Print when RLCR starts: `KDA-PHASE2-STARTED glm52/moe_gate_proj_prefill`
