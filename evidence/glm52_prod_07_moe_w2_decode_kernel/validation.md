# Production W2 decode validation log

Date: 2026-07-22

> **Draft status:** CPU checks are recorded below. GPU, profile, graph, region,
> and end-to-end rows are placeholders, not passed gates.

Commands run from the isolated Kernel-Harness or SGLang worktree. Any future
command that initializes CUDA, benchmarks, profiles, launches a server, or
starts ranks must run through `with_all_gpus_lock.sh` under this goal's
four-GPU scheduling rule.

| Check | Result / artifact |
|---|---|
| Read shared rules and goal plan | complete; source plan directory unchanged |
| `python3 testbench/bin/brief.py moe_down_proj_decode` | passed; 0 recorded runs and 0 task recipes; recurring pitfalls and KernelWiki prior art reported |
| `python3 testbench/bin/selftest.py` | passed: 24 tasks, 0 problems |
| `CUDA_VISIBLE_DEVICES= .venv/bin/python serving_native/selftest.py` | passed: 41 fixed workloads |
| CPU-only direct execution of `test_glm52_moe_overlap_contract.py` | passed: 4 tests; recipes/overlap bypass replacement, arguments and SM scope are preserved, replacement and fallback returns are correct |
| Python compilation of goal evidence/profiling scripts and SGLang wrapper/test | passed |
| Shell syntax for goal evidence/profiling scripts | passed |
| Exact post1 import, extension SHA, device-source SHA, and cache identity | provenance frozen; runtime capture PENDING |
| Three alternating stock controls for each 4/8 and 5/9 workload | PENDING |
| Fresh-input poisoned correctness for every candidate | PENDING |
| Paired alignment summary | PENDING |
| Stock and selected Nsight Systems reports | PENDING |
| Stock and selected Nsight Compute full/source/sampling reports | PENDING |
| JIT config, generated source, ptxas, PTX, and SASS inventory | PENDING |
| Repeated CUDA Graph replay | PENDING |
| TP4/DP4/EP4 diagnostic | PENDING; diagnostic only |
| TP8/DP8/EP8 full MoE region | BLOCKED on four-GPU host |
| Eight-rank SGLang end-to-end decode | BLOCKED on four-GPU host |
| Final production bucket enablement | none; stock active |

The serving-native paired JSON schema is not the frozen-task `result.json`
schema, so `testbench/bin/audit_result.py` does not apply to those files. Raw
numbers must be regenerated from the campaign summarizer and linked from this
log rather than transcribed from terminal output.
