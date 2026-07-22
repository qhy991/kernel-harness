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
correctness, latency, graph, profiler, or topology result.

## Admitted campaign

After the existing lock holder exited, the wrapper admitted the complete
campaign at `2026-07-22T16:17Z`. The direct child command was:

```text
/home/qinhaiyan/glm52-goal-runs/with_all_gpus_lock.sh \
  serving_native/tools/run_moe_w2_decode_pack_launch_campaign.sh \
  /home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a \
  /home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay
```

The child used clean measured commits Kernel-Harness
`eeef4597c86088af28b3f340016a579a15e3f028` and SGLang
`5fefdc10f4462fca3a3358737f25794aaebfc4eb`. It completed all 215 manifest
rows with zero failures and zero skips. The strict reducer exited 0 at
`2026-07-22T17:10:24Z` with zero errors and six optional graph-profile
NVTX-projection column warnings. Immutable indices are:

- manifest SHA256
  `d66b5268db5887a15d92cde9cfc658c0aafcb9a2004e72de29767d5c069aa42e`;
- summary JSON SHA256
  `e1ec90368230b9dd2a5c5f271a4f23e164db757f86b43e50bc2a519cd13bc9e4`;
- summary Markdown SHA256
  `a84e56d9ed2fd39f433e31f55e435d9809b3c0082953174933d263b1909d3ccb`.

This was the only admitted GPU measurement campaign for the goal. All
single-GPU component commands and four-rank diagnostics ran serially inside
that one outer four-GPU lock.

## Post-campaign verifier retry

A subsequent direct wrapped submission of
`python3 testbench/bin/verify_harness.py` was refused before its child started
with exit 75 because another four-GPU request was pending. A later retry after
the evidence and knowledge update was also refused with exit 75 because an
external or scheduled CUDA process was active. A final pre-commit retry was
again refused because another four-GPU request was pending or running, and the
same refusal recurred on the post-commit retry at Kernel-Harness
`6d65eb72405f3a6db1aea550a16336f8867ecdbe`. These refusals are not verifier
results. The GPU-capable verifier remains eligible for a future wrapped retry;
it must never be run bare.
