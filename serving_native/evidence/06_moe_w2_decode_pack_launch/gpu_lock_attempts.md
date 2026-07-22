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

After the CPU campaign was committed and both source worktrees were clean,
another retry at `2026-07-22T16:02:28Z` used Kernel-Harness commit
`ce8b850e0d88dbf13d46039037d0d4a2343a9426` and SGLang commit
`5fefdc10f4462fca3a3358737f25794aaebfc4eb`. Two clean-preflight submissions
were again refused before the child process started, this time with:

```text
another four-GPU request is already pending or running
```

The committed campaign inputs at that retry were:

- campaign SHA256:
  `ecf6a7638a531e1ea480fa4644875e8152d764b34cb89314efae0482d629a269`;
- strict reducer SHA256:
  `a225d19b7fc622ab2557512b65407e157d92c34ee3e9ec2ea4026c5be3eedf8b`;
- direct/reuse/registry candidate SHA256 values:
  `adf40fbb62acd5c49a26fa4a67889efb0cd1b921ad7373cd2be3017638d50401`,
  `3115a04adf44db60ab09b8f164b71b25864807023560d4b3d3ad12326cfb9e93`, and
  `59530cfdd23531524de0152e97c6bc39fc39b54398d461319637dafa60d99109`;
- stock DeepEP extension SHA256:
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`.

Exit 75 is scheduling evidence only. It supplies no CUDA environment,
correctness, latency, graph, profiler, or topology result. CPU-only source and
campaign-audit work continued, and the campaign remains eligible for a later
serialized retry.
