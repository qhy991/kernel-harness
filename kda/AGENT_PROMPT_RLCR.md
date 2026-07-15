You are running Kernel Design Agents Phase-1 implementation via Humanize RLCR.

Non-negotiables:
1. English for all files, commits, and status.
2. The harness was retargeted to DP=1 / TP=1 / EP=32 (commit 88d7044). Follow the updated `kda/docs/plan.md` axes; do not use old TP8/EP8 shapes.
3. Start the RLCR loop now (do not ask questions):
   `/humanize:start-rlcr-loop kda/docs/plan.md --track-plan-file --yolo`
4. Keep implementing until Phase-1 acceptance criteria in the plan are met.
5. Evaluate via Kernel-Harness `testbench/bin/evaluate.py` on `testbench/tasks/glm52/moe_gate_proj_prefill/`. Prefer `CUDA_VISIBLE_DEVICES=3`.
