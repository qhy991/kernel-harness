# All-GPU lock attempts

Every CUDA-capable command for this goal is submitted through
`/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh`. No flexible/single-GPU
wrapper or bare CUDA command has been used.

On 2026-07-22, repeated direct attempts to run the environment preflight were
refused before the child process started. The submitted command was:

```text
/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh <isolated-kernel-harness>/.venv/bin/python <isolated-kernel-harness>/testbench/bin/check_env.py
```

Each observed result was exit status 75 with the wrapper diagnostic:

```text
an external or scheduled CUDA process is active; retry the four-GPU lane later
```

Exit 75 is scheduling evidence only. It supplies no CUDA environment,
correctness, latency, graph, profiler, or topology result. CPU-only source and
campaign-audit work continued, and the campaign remains eligible for a later
serialized retry.
