# DeepGEMM fork RLCR constraints

- This run must use KDA-Pilot/Humanize to optimize `/home/qinhaiyan/DeepGEMM-GLM52`.
- Start from registered commit `0b39e972a2b5e3bc196df2a435eb6a4f5310ea75`.
- Hard target is strictly greater than 35% HBM for both q_b decode shapes.
- Keep the exact per-call UE8M0 pack and frozen stock reference contract.
- Final wins require a DeepGEMM source commit, commit-partitioned overlay,
  dual-version smoke, correctness, and three authoritative idle-GPU gates.
- Do not overwrite the Harness stock package or mutate unrelated campaign worktrees.
- A rigorously measured no-go is acceptable if the target is physically unreachable.
