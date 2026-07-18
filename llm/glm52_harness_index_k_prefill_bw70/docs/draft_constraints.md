## Mandatory constraints

- The official Harness task is `glm52/index_k_prefill` (operator `index_k`,
  phase `prefill`), although the user called it index_k_proj.
- The three nominal M labels all execute the identical
  S=65536,N=128,K=6144 GEMM. No fake M-dependent optimization is allowed.
- Optimize a task-local `candidate/candidate.py` copied from the clean Harness
  seed; do not modify the shared dirty Harness checkout.
- Pre-existing dirty Harness files are
  `index_k_proj_decode/candidate.py` and `o_proj_decode/candidate.py`.
- Hard target on all labels: >=70% HBM, equivalent to <=77.29 us using
  432,799,936 bytes and 8.0 TB/s peak.
- Baseline is about 100 us and 54% HBM; required gain is about 1.29x.
- Full correctness and post-timing recheck must pass.
- Confirm target with three full authoritative gates, taking per-label medians.
- Use GPU 2 unless the user changes the pin; preserve GPU 0/1 for active
  o_proj prefill/decode campaigns.
- Require NCU evidence before custom-kernel escalation.
- Record task-scoped diffs, executable candidate, run log, results, candidate
  DAG, rejected attempts, and final target/no-go verdict.
