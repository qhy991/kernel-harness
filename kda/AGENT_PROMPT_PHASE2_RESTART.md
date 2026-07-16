You are restarting Kernel Design Agents **Phase 2** for `glm52/moe_gate_proj_prefill`.

Non-negotiables:
1. English only.
2. `kda/docs/plan-phase2.md` ALREADY EXISTS. Do NOT regenerate gen-plan.
3. Keep Phase-1 WIN independence (no DeepGEMM body in run()). Push M=4096 margin / occupancy.
4. Immediately start:
   `/humanize:start-rlcr-loop kda/docs/plan-phase2.md --track-plan-file --yolo`
5. Prefer `CUDA_VISIBLE_DEVICES=3`.
6. Print when the loop is running: `KDA-PHASE2-STARTED glm52/moe_gate_proj_prefill`
