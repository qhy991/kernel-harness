# CPU-only validation

The checks in the first section are GPU-free and do not independently establish
latency, GPU correctness, profiler, graph-runtime, or EP8 acceptance. Later
sections reference the separately locked campaign and preserve its topology
limits.

## Passing checks

- `python3 testbench/bin/brief.py moe_down_proj_decode`: no prior reproducible
  task runs or recipes; the retired E=8 synthetic material is not a production
  warm start.
- `python3 testbench/bin/selftest.py`: `24 tasks, 0 problems`.
- `SGLANG_ROOT=<isolated-sglang> .venv/bin/python serving_native/selftest.py`:
  `51 fixed workloads`.
- `.venv/bin/python serving_native/tools/summarize_moe_w2_decode_pack_launch.py
  --selftest`: pass, including the fixed 215-row campaign inventory and
  profiler-window correlation fixture.
- `py_compile`/`compileall` for the changed Python files, `bash -n` for the
  serving-native shell tools, and `git diff --check`: pass.
- SGLang's changed mocked ABI test module compiles. Its execution is retained in
  the locked campaign because importing the live wrapper can query CUDA.
- `run.sh --describe` confirms distinct scopes for plan-catalogue M16/4,
  current-source M16/5, and `diagnostic_ep4_lower_level_eager_no_overlap` M16/3.

After populating the final evidence and append-only knowledge entry, the
GPU-free suite was repeated:

- task selftest: `24 tasks, 0 problems`;
- serving-native selftest: `51 fixed workloads`;
- strict campaign summarizer selftest: pass;
- knowledge lint: `13 entries, 0 problems`;
- knowledge index and distill `--check`: current;
- Python compilation for the changed harness tools/candidates and SGLang ABI
  test, shell syntax, JSON parsing, and both-worktree `diff --check`: pass; and
- campaign manifest, summary JSON/Markdown, runtime probe, and overlap ABI
  hashes still exactly match the values in `final_report.md`; and
- a post-campaign CPU check found the default
  `/home/ubuntu/wwxq/cache/sglang/glm52_opt.env` and isolated-repository
  `glm52_opt/runtime.env` absent. This is not locked campaign provenance; an
  external production lane must also resolve any `$SGLANG_GLM52_ENV_FILE`.

## Repository verifier status

The original CPU-only `python3 testbench/bin/verify_harness.py` invocation
reached the generated-task projection check and exited 1 because the configured
venv reported no CUDA, omitted tensor tables, and consequently reported all 48
generated `problem.json`/`README.md` files stale. Its earlier selftest,
knowledge, compilation, and frozen-scope checks passed. No generated or frozen
task file was edited to hide that environment-dependent projection difference.

After the successful locked campaign, GPU-capable verifier retries were
submitted through `with_all_gpus_lock.sh` but were refused with exit 75 because
an external CUDA process or another four-GPU request was active. The verifier
therefore remains a local action item and must be retried only under that
wrapper. This is distinct from the irreducible EP8 production blocker.

## Completed locked validation

The wrapper admitted one serialized campaign at measured Kernel-Harness commit
`eeef4597c86088af28b3f340016a579a15e3f028` and SGLang commit
`5fefdc10f4462fca3a3358737f25794aaebfc4eb`. It completed 215/215 manifest rows
with no failures or skips, including environment/runtime imports, packed-layout
probes, mocked ABI execution, single-GPU paired trials, 26 graph checks, 30
Nsight Systems reports, and EP4 diagnostics. The strict reducer passed with zero
errors and six warnings confined to optional graph-profile NVTX projection CSV
column detection. Exact results and hashes are in `measurement_status.md`.

EP8 server, production graph, active-overlap full-region, and end-to-end gates
remain external to this four-GPU host regardless of local scheduler access.
