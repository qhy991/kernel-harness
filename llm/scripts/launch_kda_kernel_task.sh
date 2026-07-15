#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/launch_kda_kernel_task.sh <kernel-task-dir> [extra claude args...]

Creates a task-owned git worktree, enters the LLM kernel task directory
inside that worktree, and launches Claude Code with CLAUDE_PROJECT_DIR set to
the kernel directory so official Humanize hooks stay local to that task's
.humanize state.

<kernel-task-dir> must be repo-relative, e.g.
  llm/<model_slug>__<op_slug>      (flat e2e task; usually launched via its own launch.sh)

Environment overrides:
  KDA_BASE_BRANCH       Base branch/ref for the worktree
                        (default: current checkout branch, or HEAD if detached)
  KDA_WORKTREE_BASE     Parent directory for generated worktrees
                        (default: ../KDA-Pilot-worktrees next to this repo)
  KDA_RUN_ID            Run suffix (default: timestamp-pid)
  KDA_BRANCH            Exact branch name to create
  KDA_BRANCH_PREFIX     Branch prefix when KDA_BRANCH is unset (default: kda)
  KDA_REVIEW_BASE       Exact local branch name to create for RLCR review base
  KDA_REVIEW_BASE_PREFIX
                        Review-base branch prefix when KDA_REVIEW_BASE is unset
                        (default: kda-base)
  KDA_WORKTREE_ROOT     Exact worktree path to create
  CLAUDE_BIN            Claude executable (default: claude)
  CLAUDE_MODEL          Claude model flag value (default: opus)
  CLAUDE_EFFORT         Claude effort flag value (default: max)
  KDA_BASH_BIN          Bash used for KDA-Pilot launch + spawned Claude hooks.
                        Must survive empty-array expansion under set -u
                        (default: first usable bash from PATH, Homebrew paths).
  KDA_LAUNCHER_NAME     Friendly launcher/task-card name, normally set by
                        scripts/launch_kernels/kXX_*.sh
  KDA_TASK_LABEL        Override the friendly label used for branch/worktree names
  KDA_BOOTSTRAP_DRAFT=0 Skip automatic .humanize/kernel-agent/draft.md creation
  KDA_NO_CLAUDE=1       Create the worktree and print commands without launching Claude
  IS_SANDBOX            Forwarded to the spawned Claude process (default: 1).
                        Required for Claude/Codex sessions that may run under a
                        root user inside Docker.
  HUMANIZE_CODEX_BYPASS_SANDBOX
                        Forwarded to the spawned Claude process (default: true).
                        Lets Codex inside the RLCR loop skip its per-call sandbox /
                        approval prompts. Set to anything other than true|1 to
                        re-enable the sandbox; only safe to leave on for trusted
                        dev environments (the worktree is task-isolated already).
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

TASK_DIR="${1%/}"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR" && git rev-parse --show-toplevel)"
if [[ -n "${KDA_BASE_BRANCH:-}" ]]; then
  BASE_BRANCH="$KDA_BASE_BRANCH"
else
  BASE_BRANCH="$(
    git -C "$REPO_ROOT" symbolic-ref --quiet --short HEAD ||
      git -C "$REPO_ROOT" rev-parse --verify HEAD
  )"
fi
DEFAULT_WORKTREE_BASE="$(cd "$REPO_ROOT/.." && pwd)/KDA-Pilot-Exp-worktrees"
WORKTREE_BASE="${KDA_WORKTREE_BASE:-$DEFAULT_WORKTREE_BASE}"
RUN_ID="${KDA_RUN_ID:-$(date +%Y%m%d-%H%M%S)-$$}"
TASK_SLUG="${TASK_DIR##*/}"
# Flat layout: task dir is llm/<model_slug>__<op_slug>. Model slug is the 2nd path
# component up to the "__" op separator (older layout llm/<model>/<arch>/... has no "__",
# so this is a no-op for it).
MODEL_SLUG="$(printf '%s' "$TASK_DIR" | awk -F/ '{print $2}')"
MODEL_SLUG="${MODEL_SLUG%%__*}"
[[ -z "$MODEL_SLUG" ]] && MODEL_SLUG="LLM"
LAUNCHER_NAME="${KDA_LAUNCHER_NAME:-direct}"
TASK_LABEL="${KDA_TASK_LABEL:-${LAUNCHER_NAME%.sh}}"
if [[ "$TASK_LABEL" == "direct" || -z "$TASK_LABEL" ]]; then
  TASK_LABEL="$TASK_SLUG"
fi
BRANCH_PREFIX="${KDA_BRANCH_PREFIX:-kda}"
BRANCH="${KDA_BRANCH:-${BRANCH_PREFIX}/${TASK_LABEL}-${RUN_ID}}"
REVIEW_BASE_PREFIX="${KDA_REVIEW_BASE_PREFIX:-kda-base}"
REVIEW_BASE="${KDA_REVIEW_BASE:-${REVIEW_BASE_PREFIX}/${TASK_LABEL}-${RUN_ID}}"
WORKTREE_ROOT="${KDA_WORKTREE_ROOT:-${WORKTREE_BASE}/${TASK_LABEL}-${RUN_ID}}"
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
CLAUDE_MODEL="${CLAUDE_MODEL:-opus}"
CLAUDE_EFFORT="${CLAUDE_EFFORT:-max}"

# Target arch: flat tasks record it in config.toml (arch = "b200"); the older
# layout encodes it in the path (llm/<model>/<arch>/kernels/...). Prefer config.toml,
# fall back to the path.
TASK_ARCH="$(sed -n 's/^[[:space:]]*arch[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/$TASK_DIR/config.toml" 2>/dev/null | head -1)"
case "${TASK_ARCH}::/$TASK_DIR/" in
  b200::*|*/b200/*)
    TARGET_GPU_LABEL="B200"
    # Keep B200 runners behind the public community alias; do not embed internal hostnames.
    REMOTE_HOST_HINT="ion-b200"
    ;;
  h200::*|*/h200/*)
    TARGET_GPU_LABEL="H200"
    REMOTE_HOST_HINT="ion8-h200 or ion9-h200"
    ;;
  *)
    TARGET_GPU_LABEL="target"
    REMOTE_HOST_HINT="the task prompt's target host"
    ;;
esac

# Optional pinned single GPU. Leave KDA_GPU_ID unset for the default autonomous
# idle-GPU selection policy; set it only when the user explicitly wants a fixed
# GPU id.
GPU_PIN_DESC=""
if [[ -n "${KDA_GPU_ID:-}" ]]; then
  if [[ ! "$KDA_GPU_ID" =~ ^[0-9]+$ ]]; then
    echo "error: KDA_GPU_ID must be a non-negative integer GPU id: $KDA_GPU_ID" >&2
    exit 2
  fi
  GPU_PIN_DESC=" single id=$KDA_GPU_ID"
fi

bash_is_kda_safe() {
  local candidate="$1"
  [[ -n "$candidate" && -x "$candidate" ]] || return 1
  "$candidate" -c 'set -euo pipefail; a=(); : "${a[@]}"; [[ ${BASH_VERSINFO[0]} -gt 3 ]]' >/dev/null 2>&1
}

find_kda_bash() {
  local candidate
  if [[ -n "${KDA_BASH_BIN:-}" ]]; then
    bash_is_kda_safe "$KDA_BASH_BIN" && printf '%s\n' "$KDA_BASH_BIN"
    return
  fi

  for candidate in "$(command -v bash 2>/dev/null || true)" /opt/homebrew/bin/bash /usr/local/bin/bash; do
    if bash_is_kda_safe "$candidate"; then
      printf '%s\n' "$candidate"
      return
    fi
  done
}

KDA_SELECTED_BASH="$(find_kda_bash || true)"
if [[ -z "$KDA_SELECTED_BASH" ]]; then
  echo "error: KDA-Pilot requires a modern bash for Humanize hooks; /bin/bash 3.2 is not supported" >&2
  echo "hint: install Homebrew bash and/or set KDA_BASH_BIN=/opt/homebrew/bin/bash" >&2
  exit 127
fi
KDA_SELECTED_BASH_DIR="$(cd "$(dirname "$KDA_SELECTED_BASH")" && pwd)"
KDA_LAUNCH_PATH="$KDA_SELECTED_BASH_DIR:$PATH"

if ! bash_is_kda_safe "$BASH"; then
  if [[ "${KDA_BASH_REEXECED:-}" == "1" ]]; then
    echo "error: failed to re-exec KDA-Pilot with safe bash: $KDA_SELECTED_BASH" >&2
    exit 127
  fi
  export KDA_BASH_REEXECED=1
  export KDA_BASH_BIN="$KDA_SELECTED_BASH"
  export PATH="$KDA_LAUNCH_PATH"
  exec "$KDA_SELECTED_BASH" "$0" "$TASK_DIR" "$@"
fi

if [[ "$TASK_DIR" = /* || "$TASK_DIR" == *".."* ]]; then
  echo "error: task dir must be repo-relative and must not contain '..': $TASK_DIR" >&2
  exit 2
fi

if [[ ! -d "$REPO_ROOT/$TASK_DIR" ]]; then
  echo "error: task dir does not exist in repo: $REPO_ROOT/$TASK_DIR" >&2
  exit 2
fi

if [[ "${KDA_NO_CLAUDE:-}" != "1" ]] && ! command -v "$CLAUDE_BIN" >/dev/null 2>&1; then
  echo "error: Claude executable not found: $CLAUDE_BIN" >&2
  exit 127
fi

if ! git -C "$REPO_ROOT" rev-parse --verify --quiet "$BASE_BRANCH" >/dev/null; then
  echo "error: base branch/ref not found: $BASE_BRANCH" >&2
  exit 2
fi

if ! git -C "$REPO_ROOT" cat-file -e "$BASE_BRANCH:$TASK_DIR" 2>/dev/null; then
  echo "error: base branch/ref does not contain task dir: $BASE_BRANCH:$TASK_DIR" >&2
  echo "hint: commit the kernel task folder or set KDA_BASE_BRANCH to a ref that contains it" >&2
  exit 2
fi

if [[ -e "$WORKTREE_ROOT" ]]; then
  echo "error: worktree path already exists: $WORKTREE_ROOT" >&2
  echo "hint: set KDA_RUN_ID or KDA_WORKTREE_ROOT to choose a fresh path" >&2
  exit 2
fi

if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/$REVIEW_BASE"; then
  echo "error: review base branch already exists: $REVIEW_BASE" >&2
  echo "hint: set KDA_RUN_ID or KDA_REVIEW_BASE to choose a fresh branch" >&2
  exit 2
fi

mkdir -p "$WORKTREE_BASE"

echo "== KDA-Pilot ${MODEL_SLUG} KDA task launcher =="
echo "repo:      $REPO_ROOT"
echo "launcher:  $LAUNCHER_NAME"
echo "label:     $TASK_LABEL"
echo "task:      $TASK_DIR"
echo "gpu:       $TARGET_GPU_LABEL$GPU_PIN_DESC ($REMOTE_HOST_HINT)"
echo "base:      $BASE_BRANCH"
echo "review:    $REVIEW_BASE"
echo "branch:    $BRANCH"
echo "worktree:  $WORKTREE_ROOT"
echo "bash:      $KDA_SELECTED_BASH ($("$KDA_SELECTED_BASH" --version | head -1))"
echo

git -C "$REPO_ROOT" branch "$REVIEW_BASE" "$BASE_BRANCH"
git -C "$REPO_ROOT" worktree add -b "$BRANCH" "$WORKTREE_ROOT" "$BASE_BRANCH"
# KDA-Pilot-Exp usually vendors knowledge via a symlink to KDA-Pilot/external
# (not git submodules). Only run submodule update when .gitmodules exists and
# external is a real directory checkout, not a symlink.
if [[ -f "$WORKTREE_ROOT/.gitmodules" && ! -L "$WORKTREE_ROOT/external" ]]; then
  git -C "$WORKTREE_ROOT" submodule update --init --recursive \
    || echo "warning: submodule init failed; run 'git submodule update --init --recursive' in the worktree" >&2
else
  echo "note: skipping submodule update (external is symlink or no .gitmodules)"
fi

cd "$WORKTREE_ROOT/$TASK_DIR"

# Absolute Kernel-Harness checkout (worktree symlink may break if not committed as symlink)
export KDA_HARNESS_ROOT="${KDA_HARNESS_ROOT:-/home/qinhaiyan/Kernel-Harness}"
if [[ ! -d "$KDA_HARNESS_ROOT/testbench/tasks/glm52/o_proj_decode" ]]; then
  echo "error: Kernel-Harness o_proj_decode not found at $KDA_HARNESS_ROOT" >&2
  exit 2
fi


if [[ -n "${KDA_GPU_ID:-}" ]]; then
  GPU_SELECTION_POLICY="- This task is explicitly pinned to one ${TARGET_GPU_LABEL} GPU: id ${KDA_GPU_ID}. Export REMOTE_GPU_ID=${KDA_GPU_ID}, optionally set CUDA_VISIBLE_DEVICES=${KDA_GPU_ID}, and use exactly that one GPU for local baseline, candidate, correctness, benchmark, profiler, and NCU commands in this run.
- Before measuring, verify GPU ${KDA_GPU_ID} is completely idle: no active compute processes, utilization around 0-1%, and memory at the driver baseline / near empty. If it is busy, keep polling that exact GPU until it becomes completely idle. Do not ask the user, do not measure on another GPU, and do not run on a busy card unless the user explicitly changes KDA_GPU_ID.
- Never wait for all GPUs on the machine to become idle. This task needs one idle target GPU, not an 8-GPU serving slot."
else
  GPU_SELECTION_POLICY="- Before any GPU work, autonomously inspect the matching target host and select one completely idle ${TARGET_GPU_LABEL} GPU: no active compute processes, utilization around 0-1%, and memory at the driver baseline / near empty. Export that id as REMOTE_GPU_ID, optionally set CUDA_VISIBLE_DEVICES to that id, and use it consistently for local baseline, candidate, correctness, benchmark, profiler, and NCU commands in the current run.
- If no completely idle ${TARGET_GPU_LABEL} GPU is available, keep polling with short reconnecting nvidia-smi checks until one appears. Do not ask the user, do not switch hosts, and do not run measurements on a busy GPU.
- Never wait for all GPUs on the machine to become idle. This task needs one idle target GPU, not an 8-GPU serving slot.
- Re-check the selected GPU immediately before and after every correctness, benchmark, profiler, or NCU run. Discard performance data from any run whose before/after checks are not completely idle except for the current task process itself."
fi

if [[ "${KDA_BOOTSTRAP_DRAFT:-1}" != "0" ]]; then
  mkdir -p .humanize/kernel-agent
  DRAFT_FILE=".humanize/kernel-agent/draft.md"
  if [[ ! -f "$DRAFT_FILE" ]]; then
    {
      cat <<EOF
# Humanize Gen-Plan Draft For ${TASK_SLUG}

Use this draft to generate a Humanize RLCR implementation plan for the
${MODEL_SLUG} Kernel-Harness o_proj campaign (KDA-Pilot-Exp). Preserve the source
prompt's harness task path, frozen M sweep, evaluate/integrate gates, and
prior knowledge constraints.

## Source Prompt

The task source is the local \`prompt.md\` below.

\`\`\`markdown
EOF
      cat prompt.md
      cat <<EOF
\`\`\`

## Mandatory Humanize/KDA-Pilot-Exp Constraints (Kernel-Harness bridge)

- This campaign uses KDA-Pilot launchers + Humanize/RLCR, but the **code under test**
  lives in the sibling Kernel-Harness checkout (symlinked at repo root as
  `Kernel-Harness/`).
- Keep `.humanize*` untracked in this experiment worktree.
- Use official Humanize commands (`/humanize:gen-plan`, `/humanize:start-rlcr-loop`).
  Do not use any vendored Humanize from KDA-Pilot.
- **KERNEL-HARNESS BOUNDARY (not standalone KDA baseline/solution):**
  - Edit ONLY: `Kernel-Harness/testbench/tasks/glm52/o_proj_decode/solution.py`
    (resolve via `${KDA_HARNESS_ROOT:-$WORKTREE_ROOT/Kernel-Harness}` or the worktree symlink `Kernel-Harness/`).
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
  HARNESS_ROOT="${KDA_HARNESS_ROOT:-$WORKTREE_ROOT/Kernel-Harness}"
  cd "$HARNESS_ROOT"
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
- **Read before implementing:**
  - local `prompt.md` + `config.toml`
  - `${WORKTREE_ROOT}/llm/docs/KERNEL_HARNESS_AGENTS.md`
  - `${WORKTREE_ROOT}/llm/docs/AGENT_INTEGRATION.md`
  - `${WORKTREE_ROOT}/llm/docs/HARNESS_DESIGN.md`
  - existing knowledge entry for o_proj (memory-bound / prior no-win lessons)
- **Evidence skills:** read `${WORKTREE_ROOT}/external/KernelWiki/SKILL.md` and
  `${WORKTREE_ROOT}/external/ncu-report-skill/SKILL.md` when choosing the next edit.
  For this small-M FP8 GEMM, interpret NCU as **memory-bound** (DRAM/L2, load/store)
  first; do not chase Python-wrapper wins — CUPTI times device kernels.
- Keep experiment notes / Humanize plans under this task folder
  (`docs/results.md`, `docs/run_log.md`). Kernel code changes land in Kernel-Harness.
- Do not fabricate evaluate/NCU/integrate evidence.
- Prefer an evidence-backed **no-go** over reward hacking if DeepGEMM is already at
  the bandwidth floor (see prior knowledge). A no-go still requires: baseline numbers,
  ≥1 reasoned attempt, correctness status, and named bound.
- Do not implement long runs before RLCR is active
  (`/humanize:gen-plan` then `/humanize:start-rlcr-loop`).

## Default Decision Policy

The plan should minimize user-choice prompts during RLCR. Bake these defaults
into the plan unless the source prompt explicitly says otherwise:

- Single-GPU ${TARGET_GPU_LABEL} validation is a normal part of the loop. After
  local scaffold, correctness, and implementation checks are ready, proceed to
  one idle target GPU autonomously.
- Use the matching target host (${REMOTE_HOST_HINT}) unless the source prompt
  provides a stricter host choice, but use it only as a single-GPU standalone
  runner. Do not start a live SGLang server or require TP/EP/multi-GPU setup for
  this task.
${GPU_SELECTION_POLICY}
- Treat minimal, reversible, task-owned setup work as approved: creating remote
  workspaces, checking out commits, building inside the task workspace,
  installing local editable packages there, collecting standalone benchmark or
  profiler evidence, and writing benchmark/NCU/timeline artifacts.
- If the dependency stack cannot run the baseline, create a task-owned remote
  workspace and pin/rebuild dependencies there. Ask only if the matching commit
  cannot be inferred, the rebuild repeatedly fails, or a destructive change
  outside the task workspace would be required.
- Do not finalize an evidence-backed no-go just because the first candidate did
  not win. A no-go needs correctness, baseline numbers, candidate attempts,
  benchmark or NCU evidence, and a named active bound or blocker.

## Expected Plan Shape

- Recover the baseline source, exact Python-interface callsite, and captured
  workload shape set.
- Resolve upstream SGLang \`main\` to its latest commit, copy the matching
  baseline source into \`baseline/\`, and record upstream URL, branch, commit,
  resolution time, copied files, and local edits in
  \`docs/baseline_source.md\`.
- Define matching baseline and candidate entry points using the same ABI,
  argument order, stream behavior, output allocation policy, and build path.
- Fill \`bench/correctness.py\` before optimization, covering every retained
  captured variant or an explicitly justified representative subset.
- Establish \`bench/benchmark.py\`, frozen workloads, and immutable baseline
  numbers.
- Group the captured shapes into regimes, decide where one kernel suffices vs
  where per-shape specialized kernels plus runtime dispatch are needed, and make
  uncovered shapes fall back to the baseline.
- Rank candidate directions by expected benefit and risk.
- Implement bounded optimization attempts under RLCR.
- At the start of every RLCR iteration, record the refreshed KernelWiki,
  ncu-report-skill, and (for warp-specialized candidates)
  warp-specialization-report-skill context that affects the next edit, or
  explain why no new query/profile is needed for that iteration.
- Include a single-GPU measurement phase that records selected host/GPU
  id/model, before/after GPU idleness, exact commands, benchmark artifacts,
  optional NCU artifacts, and any warp-specialization timelines.
- Do not plan or require a live \`sglang serve\`, cookbook command replay,
  \`run_capture\`, or multi-GPU e2e validation. If the source prompt mentions an
  e2e scenario, treat it as provenance explaining why the kernel was selected;
  validation for this RLCR task is the task-local standalone benchmark.
- Use NCU/profile and warp-specialization-timeline evidence for non-obvious
  bottlenecks.
- Update \`docs/results.md\` (including the per-shape dispatch table and
  per-regime baseline-vs-candidate numbers) and keep raw
  benchmark/profiler/timeline artifacts in this kernel folder before final
  completion.
- Before committing or opening a PR, inspect the staged diff and exclude raw
  NCU reports, Nsight traces, profiler directories, warp-timeline dumps,
  temporary harness binaries, build outputs, scratch logs, failed experiment
  dumps, and large intermediate benchmark files.
EOF
    } > "$DRAFT_FILE"
  fi
fi

echo
echo "== Claude project root =="
echo "$PWD"
echo
echo "Draft: .humanize/kernel-agent/draft.md"
echo "Inside Claude Code, use:"
echo "/humanize:gen-plan --input .humanize/kernel-agent/draft.md --output .humanize/kernel-agent/refined-plan.md --direct"
echo "/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md --skip-quiz --claude-answer-codex --max 12 --codex-model gpt-5.5:xhigh --codex-timeout 5400 --base-branch $REVIEW_BASE"
echo

if [[ "${KDA_NO_CLAUDE:-}" == "1" ]]; then
  echo "KDA_NO_CLAUDE=1 set; worktree prepared without launching Claude."
  exit 0
fi

exec env \
  PATH="$KDA_LAUNCH_PATH" \
  SHELL="$KDA_SELECTED_BASH" \
  KDA_BASH_BIN="$KDA_SELECTED_BASH" \
  CLAUDE_PROJECT_DIR="$PWD" \
  IS_SANDBOX="${IS_SANDBOX:-1}" \
  HUMANIZE_CODEX_BYPASS_SANDBOX="${HUMANIZE_CODEX_BYPASS_SANDBOX:-true}" \
  "$CLAUDE_BIN" \
  --permission-mode bypassPermissions \
  --model "$CLAUDE_MODEL" \
  --effort "$CLAUDE_EFFORT" \
  "$@"
