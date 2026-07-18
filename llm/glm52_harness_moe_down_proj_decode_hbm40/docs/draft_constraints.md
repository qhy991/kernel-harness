## Mandatory constraints

- Official task: `glm52/moe_down_proj_decode`.
- Both M=16 and M=32 must reach >=40% HBM.
- Latency ceilings: M16 <=32.041 us; M32 <=32.617 us.
- Optimize a task-local candidate copied from the clean Harness seed.
- Do not touch the shared dirty Harness checkout.
- GPU 0 is shared by explicit user choice. Discard interference-contaminated
  results; final confirmation requires exclusive-idle GPU checks.
- Full masked-grouped correctness and post-timing checks must pass.
- Confirm with per-shape medians from three authoritative gates.
- Stateless candidate only; all per-call conversion work must be timed.
- Require NCU evidence before custom-kernel escalation.
- Record environment, interference checks, task-scoped diffs, candidate,
  attempts, profiler evidence, and final target/no-go verdict.
