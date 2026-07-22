# CPU-only validation

This record contains no latency, GPU correctness, profiler, graph-runtime, or
EP8 acceptance claim.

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

## Repository verifier limitation

`python3 testbench/bin/verify_harness.py` reaches the generated-task projection
check and exits 1 because the configured venv reports no CUDA, omits tensor
tables, and consequently reports all 48 generated `problem.json`/`README.md`
files stale. The verifier's selftest, knowledge lint/index/distill, Python
compilation, and frozen-scope diff check pass before that failure. No generated
or frozen task file was edited to hide this environment-dependent projection
difference. The pointer audit also reports the absent historical
`runs/index.jsonl` as advisory corpus state.

## Pending locked validation

The following remain pending until `with_all_gpus_lock.sh` admits the campaign:
environment/runtime import checks, exact packed-layout runtime probes, mocked
ABI execution, single-GPU paired trials, CUDA-graph liveness, Nsight Systems
profiles, and lower-level EP4 diagnostics. EP8 server/graph/full-region gates
are external to this four-GPU host regardless of local lock availability.
