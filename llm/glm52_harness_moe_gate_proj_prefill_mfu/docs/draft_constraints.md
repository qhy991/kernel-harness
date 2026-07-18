## Mandatory constraints

- Official task: `glm52/moe_gate_proj_prefill`, operator `moe_gate`, prefill.
- Hard targets: all shapes >=60% MFU; M=2048 and M=4096 >=67% MFU.
- Equivalent latency ceilings: M1024 <=76.355 us, M2048 <=136.755 us,
  M4096 <=273.510 us using the frozen 4.50 PFLOP/s FP8 peak.
- Optimize a task-local candidate copied from the clean Harness seed. Do not
  modify the shared dirty Harness checkout.
- Pre-existing dirty Harness files are `index_k_proj_decode/candidate.py`,
  `o_proj_decode/candidate.py`, and `o_proj_prefill/candidate.py`.
- Full masked-grouped correctness and post-timing checks must pass.
- Confirm the target using per-shape medians from three authoritative gates.
- Use GPU 3 unless the user changes the pin; GPUs 0/1/2 belong to active
  campaigns.
- Stateless candidate only. Any per-call conversion cost must be timed.
- Start with DeepGEMM specialization; require NCU evidence before custom-kernel
  escalation.
- Record task-scoped diffs, executable candidate, run log, results, candidate
  DAG, rejected attempts, profiler evidence, and final target/no-go verdict.
