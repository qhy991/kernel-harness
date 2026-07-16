You are restarting Kernel Design Agents **Phase 2** for `glm52/index_k_proj_decode`.

Non-negotiables:
1. English only.
2. `kda/docs/plan-phase2.md` ALREADY EXISTS. Do NOT regenerate gen-plan.
3. Continue from the current solution.py checkpoint (WIP fused split-K may already be present). Raise WIN margin to >=1.25x without regressing correctness.
4. Immediately start:
   `/humanize:start-rlcr-loop kda/docs/plan-phase2.md --track-plan-file --yolo`
5. Prefer `CUDA_VISIBLE_DEVICES=3`.
6. Print when the loop is running: `KDA-PHASE2-STARTED glm52/index_k_proj_decode`
