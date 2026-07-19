#!/usr/bin/env bash
# KDA-Pilot-Exp launcher: q_b_decode via shared DeepGEMM-GLM52 fork.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR" && git rev-parse --show-toplevel)"
KDA_LAUNCHER_NAME="${KDA_LAUNCHER_NAME:-$(basename "$SCRIPT_DIR").sh}"
export KDA_LAUNCHER_NAME
CLAUDE_MODEL="${CLAUDE_MODEL:-opus}"
export CLAUDE_MODEL
export KDA_HARNESS_ROOT="${KDA_HARNESS_ROOT:-/home/qinhaiyan/Kernel-Harness}"
export DEEPGEMM_GLM52_ROOT="${DEEPGEMM_GLM52_ROOT:-/home/qinhaiyan/DeepGEMM-GLM52}"
TASK_REL="${SCRIPT_DIR#"$REPO_ROOT"/}"
exec "$REPO_ROOT/llm/scripts/launch_kda_kernel_task.sh" "$TASK_REL" "$@"
