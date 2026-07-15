# KDA-Pilot-Exp

Experiment workspace that runs **Kernel-Harness GLM-5.2 kernel campaigns** using
**KDA-Pilot-style launchers + Humanize/RLCR** (draft → gen-plan → RLCR).

This is **not** a fork of every KDA-Pilot diffusion task. It bridges:

| Layer | Where |
|---|---|
| Launch / worktree / Claude / Humanize draft | this repo (`llm/*/launch.sh`) |
| Correctness + CUPTI performance gate | `/home/qinhaiyan/Kernel-Harness` |
| KernelWiki / ncu skills | symlink → `KDA-Pilot/external` |

## First campaign

**`llm/glm52_harness_o_proj_decode`** — GLM-5.2 Attention O Projection (decode).

Known hard: harness knowledge already records **no-win** / memory-bound at M=16,32.
The campaign is still a valid exercise of the KDA practice rules (fixed workload,
evidence-backed attempts, honest no-go allowed).

## Quick start

```bash
cd /home/qinhaiyan/KDA-Pilot-Exp

# 1) Prepare isolated worktree only (recommended first)
KDA_NO_CLAUDE=1 llm/glm52_harness_o_proj_decode/launch.sh

# 2) Or prepare + start Claude (Opus / max effort by default)
llm/glm52_harness_o_proj_decode/launch.sh
```

Inside Claude Code (launcher prints the exact flags):

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 8 ...
```

Pin a GPU: `KDA_GPU_ID=0 KDA_NO_CLAUDE=1 llm/glm52_harness_o_proj_decode/launch.sh`

## Gate commands (always from Kernel-Harness)

```bash
export KDA_HARNESS_ROOT=/home/qinhaiyan/Kernel-Harness
cd "$KDA_HARNESS_ROOT"
.venv/bin/python testbench/bin/evaluate.py \
  testbench/tasks/glm52/o_proj_decode --repeat 3
```

Edit only: `testbench/tasks/glm52/o_proj_decode/solution.py`.

## Layout

```text
KDA-Pilot-Exp/
  Kernel-Harness -> ../Kernel-Harness          # symlink
  external       -> ../KDA-Pilot/external      # KernelWiki / ncu
  llm/
    scripts/launch_kda_kernel_task.sh          # adapted from KDA-Pilot
    glm52_harness_o_proj_decode/
      launch.sh
      prompt.md
      config.toml
      docs/
```

Worktrees default to: `../KDA-Pilot-Exp-worktrees/`
