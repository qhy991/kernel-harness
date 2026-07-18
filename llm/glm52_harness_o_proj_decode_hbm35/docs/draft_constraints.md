## Mandatory constraints

- Shared Kernel-Harness is dirty at campaign start:
  `o_proj_decode/candidate.py` and unrelated
  `index_k_proj_decode/candidate.py` are modified.
- Preserve those files. Optimize a byte-for-byte seed copied to the campaign's
  task-local `candidate/candidate.py`; evaluate through `run.sh --candidate`.
- Record the initial Harness candidate SHA and task-local seed SHA.
- Frozen shapes are M=16 and M=32, N=6144, K=16384.
- Hard target is >=35% HBM on both shapes, corresponding to <=36.13 us and
  <=36.29 us under the frozen byte model and 8 TB/s denominator.
- All correctness checks and post-timing recheck must pass.
- Three authoritative full gates confirm TARGET MET by per-shape median.
- Use a B200 GPU distinct from any concurrent prefill campaign.
- Maintain task-scoped diffs and never claim the whole Harness tree is clean.
- Read KernelWiki and ncu-report-skill before selecting custom-kernel work.
- Keep executable candidate, run log, results, attempt DAG, and NCU evidence in
  this campaign worktree.
