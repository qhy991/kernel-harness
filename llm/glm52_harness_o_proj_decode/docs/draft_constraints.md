## Mandatory Humanize/KDA-Pilot-Exp Constraints (Kernel-Harness bridge)

- This campaign uses KDA-Pilot launchers + Humanize/RLCR, but the **code under test**
  lives in the sibling Kernel-Harness checkout (symlinked at repo root as
  `Kernel-Harness/`).
- Keep `.humanize*` untracked in this experiment worktree.
- Use official Humanize commands (`/humanize:gen-plan`, `/humanize:start-rlcr-loop`).
  Do not use any vendored Humanize from KDA-Pilot.
- **KERNEL-HARNESS BOUNDARY (not standalone KDA baseline/solution):**
  - Edit ONLY: `Kernel-Harness/testbench/tasks/glm52/o_proj_decode/solution.py`
    (resolve via `$KDA_HARNESS_ROOT` or the worktree symlink `Kernel-Harness/`).
  - Do NOT invent a separate `baseline/` CUDA pair for this campaign unless the user
    asks; `reference.py` in the harness task is already the oracle + latency baseline.
  - Do NOT modify `reference.py`, `workload.jsonl`, `definition.json`, or harness
    infrastructure (`testbench/bin/*`, `harness/*`) unless the user explicitly asks.
  - Do NOT start `sglang serve` / multi-GPU e2e as part of the normal RLCR loop.
- **Frozen workloads:** M sweep is already frozen in
  `Kernel-Harness/testbench/tasks/glm52/o_proj_decode/workload.jsonl` (M=16,32).
  Do not drop slow shapes after seeing results.
- **Mandatory gate commands** (from Kernel-Harness repo root, using `.venv` only):
  ```bash
  cd "$KDA_HARNESS_ROOT"
  .venv/bin/python testbench/bin/knowledge.py query --task glm52/o_proj_decode
  .venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --max-workloads 1 --no-baseline
  .venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --repeat 3
  ```
  Authoritative WIN = exit code 0 from `--repeat 3` (correct on every shape AND
  faster on every shape). Advisory only: `python -m harness.profile ...`.
- On WIN with drop-in contract:
  ```bash
  .venv/bin/python testbench/bin/integrate.py testbench/tasks/glm52/o_proj_decode
  .venv/bin/python testbench/bin/agent_closeout.py glm52/o_proj_decode --repeat 3 --owner qinhaiyan
  ```
- **Read before implementing:** local `prompt.md` + `config.toml`, plus
  `llm/docs/KERNEL_HARNESS_AGENTS.md`, `AGENT_INTEGRATION.md`, `HARNESS_DESIGN.md`,
  and the existing o_proj knowledge entry (memory-bound / prior no-win).
- **Evidence skills:** read `external/KernelWiki/SKILL.md` and
  `external/ncu-report-skill/SKILL.md` when choosing the next edit. Treat this
  small-M FP8 GEMM as **memory-bound** first; CUPTI times device kernels, so
  Python-wrapper bypasses do not count.
- Keep notes under this task folder (`docs/results.md`, `docs/run_log.md`).
  Kernel code changes land in Kernel-Harness.
- Do not fabricate evaluate/NCU/integrate evidence.
- Prefer an evidence-backed **no-go** over reward hacking if DeepGEMM is already
  at the bandwidth floor. A no-go still needs baseline numbers, >=1 reasoned
  attempt, correctness status, and a named bound.
- Do not implement long runs before RLCR is active
  (`/humanize:gen-plan` then `/humanize:start-rlcr-loop`).
