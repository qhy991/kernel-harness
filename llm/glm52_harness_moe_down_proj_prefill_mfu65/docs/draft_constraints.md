## Mandatory constraints

- Official task: `glm52/moe_down_proj_prefill`.
- Every M shape must reach >=65% MFU.
- Latency ceilings: M1024 <=70.481 us, M2048 <=140.963 us,
  M4096 <=281.926 us.
- Use a task-local copy of the clean candidate; do not edit dirty Harness.
- GPU 1 is shared by user policy. Discard contaminated measurements and require
  an idle GPU for three-run final confirmation.
- Full masked correctness and post-timing checks must pass.
- Stateless candidate; include all per-call conversions in timing.
- NCU evidence is required before custom-kernel escalation.
- Record environment, GPU-idle checks, task-scoped diffs, attempts, candidate,
  profiler evidence, and target/no-go verdict.
