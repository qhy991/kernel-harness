# Run Log — glm52 / o_proj_decode (Kernel-Harness, B200)

- Date (UTC): 2026-07-16
- Host: dry-vm-embraces-fin-03
- Harness root: /home/qinhaiyan/Kernel-Harness (KDA_HARNESS_ROOT); worktree Kernel-Harness/ symlink not materialized — resolved real path.
- Python: /home/qinhaiyan/Kernel-Harness/.venv/bin/python (conda env `sglang`); torch 2.11.0+cu130, cuda 13.0.
- GPU policy: pinned B200 GPU id 0. Exported `REMOTE_GPU_ID=0 CUDA_VISIBLE_DEVICES=0` for every measurement.

## GPU idle checks (GPU 0)
- Pre-work: util 0%, mem 0 MiB, no compute procs (all four B200s idle).
- Pre-probe recheck: util 0%, mem 0.
- Post-run recheck: util 0%, mem 0.
- Never waited on other GPUs; only GPU 0 used for baseline, probe, gate, integrate, closeout.

## Commands run (from $KDA_HARNESS_ROOT, .venv only, env REMOTE_GPU_ID=0 CUDA_VISIBLE_DEVICES=0)
1. Fast probe (current solution == reference):
   `.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --max-workloads 1 --no-baseline`
   → M=16 32.86 us, 3095 GB/s, 38.69% HBM peak, memory-bound (exit 1, no-baseline).
2. Baseline (both shapes, live):
   `.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --repeat 3`
   → solution==reference: M=16 base 32.91 us / M=32 base 33.26 us, ~38% HBM peak, exit 1 (correct, ~1.0). `.baseline_cache.json` created.
3. Edited ONLY `solution.py` `run()`: dispatch `deep_gemm.fp8_gemm_nt((x_fp8,x_scale),(w_fp8,w_scale),out,compiled_dims="nk")` + `import deep_gemm`.
4. Correctness/latency probe (both shapes):
   `.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --no-baseline`
   → M=16 30.56 us / M=32 31.33 us, correct (rel_err 0), 41.6% / 40.7% HBM peak.
5. Authoritative gate:
   `.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --repeat 3`
   → **exit 0 WIN**: sp_cons 1.078 (M=16) / 1.061 (M=32), geomean 1.0715, min_speedup_conservative 1.0612.
6. Drop-in:
   `.venv/bin/python testbench/bin/integrate.py testbench/tasks/glm52/o_proj_decode`
   → DROP-IN VERIFIED (invoked=1, match_ratio=1.0, shape_ok, restored, no nan/inf), exit 0.
7. Closeout:
   `.venv/bin/python testbench/bin/agent_closeout.py glm52/o_proj_decode --repeat 3 --owner qinhaiyan`
   → exit 0, win=true, drop_in_verified=true, geomean 1.071, min_speedup_conservative 1.0633.

## Scope check
- `git -C /home/qinhaiyan/Kernel-Harness status --porcelain -- testbench/tasks/glm52/o_proj_decode/`
  → ` M testbench/tasks/glm52/o_proj_decode/solution.py` (only file changed; +11/-3). reference.py / workload.jsonl / definition.json / harness infra untouched. M sweep not edited.
- No fabricated evidence; all numbers copied from live harness stdout (VERDICT_JSON / CLOSEOUT_JSON).
