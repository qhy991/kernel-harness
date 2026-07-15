# KDA-Pilot-Exp Prompt: GLM-5.2 o_proj_decode (Kernel-Harness)

Target GPU: **NVIDIA B200** (one idle GPU). Campaign style: KDA-Pilot launcher +
Humanize/RLCR. Code + gate: **Kernel-Harness**.

## Optimization Target

- Model: `zai-org/GLM-5.2-FP8` (harness slug `glm52`)
- Op: Attention O Projection, **decode**
- Family: `fp8-linear-gemm`
- Backend / oracle: SGLang DeepGEMM `w8a8_block_fp8` (Blackwell), via
  `Kernel-Harness/testbench/tasks/glm52/o_proj_decode/reference.py`
- Candidate file to edit (**only**):
  `Kernel-Harness/testbench/tasks/glm52/o_proj_decode/solution.py`
- Frozen shapes: `workload.jsonl` M ∈ {16, 32}
  (deployment metadata: B200 DP1/TP1/EP32; do not retune the sweep mid-run)

Resolve harness root as `$KDA_HARNESS_ROOT` (default `/home/qinhaiyan/Kernel-Harness`)
or the repo symlink `Kernel-Harness/`.

## Success / Failure Criteria (executable)

1. Correctness: match `reference.py` output within task tolerances
   (`max_atol=0.1`, `max_rtol=0.05`, `required_matched_ratio=0.999`) on **every** shape.
2. Performance gate (authoritative):
   ```bash
   cd "$KDA_HARNESS_ROOT"
   .venv/bin/python testbench/bin/evaluate.py \
     testbench/tasks/glm52/o_proj_decode --repeat 3
   ```
   Exit **0** = WIN (correct AND faster on every shape). Exit 1 = correct, not faster.
   Exit 2 = incorrect / incomplete.
3. On WIN (drop-in contract):
   ```bash
   .venv/bin/python testbench/bin/integrate.py testbench/tasks/glm52/o_proj_decode
   .venv/bin/python testbench/bin/agent_closeout.py glm52/o_proj_decode \
     --repeat 3 --owner qinhaiyan
   ```
4. Always end with a knowledge note / `docs/results.md` (WIN or evidence-backed no-go).

## Hard Rules (Practice Rules / Harness)

1. Fix the benchmark before reading for wins: do not edit `workload.jsonl` or
   drop slow M after seeing results.
2. Same interface as `reference.py` `run(...)` — no lighter wrapper-only “wins”;
   `evaluate.py` times **CUPTI device kernels**, not Python packaging.
3. Interpret prior NCU/roofline: this task is **memory-bandwidth bound** at small M
   (reading a large FP8 weight for 16–32 rows). Focus DRAM/L2 / load-store; do not
   invent serving-side TTFT wins here.
4. Read knowledge first:
   ```bash
   .venv/bin/python testbench/bin/knowledge.py query --task glm52/o_proj_decode
   ```
   Prior session already recorded **no-win** + dead ends (wrapper bypass, wrong
   scale layout, Triton path, num_sms sweep). Do not repeat those without new
   evidence.
5. Do not start live SGLang serve / TP8 e2e inside RLCR unless the user asks.
6. Prefer evidence-backed **no-go** over reward hacking if already at the DeepGEMM
   bandwidth floor.

## Humanize Command Order (explicit — launcher does not auto-start RLCR)

After `launch.sh` prepares the worktree and draft:

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 8 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```

(Use the exact `--base-branch` printed by the launcher.)

## Quick Loop Cheatsheet

```bash
cd "$KDA_HARNESS_ROOT"
# fast probe
.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode \
  --max-workloads 1 --no-baseline
# authoritative
.venv/bin/python testbench/bin/evaluate.py testbench/tasks/glm52/o_proj_decode --repeat 3
# advisory roofline
PYTHONPATH=testbench .venv/bin/python -m harness.profile \
  testbench/tasks/glm52/o_proj_decode
```

## Environment And Runner

- Prefer one idle local **B200** (`nvidia-smi`); export `REMOTE_GPU_ID` /
  `CUDA_VISIBLE_DEVICES` to that id.
- Harness Python: **only** `Kernel-Harness/.venv` (run `./testbench/setup_env.sh` +
  `check_env.py` if missing).
- Optional pin: `KDA_GPU_ID=<n>` when calling `launch.sh`.

## Write-ups In This Task Folder

Keep campaign notes here (not only in chat):

- `docs/run_log.md` — host, GPU id, idle checks, commands
- `docs/results.md` — VERDICT_JSON summary, attempts, WIN/no-go + named bound
- `docs/prior_knowledge.md` — short digest of knowledge.py hits (optional update)
