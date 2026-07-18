#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR" && git rev-parse --show-toplevel)"
export KDA_LAUNCHER_NAME="${KDA_LAUNCHER_NAME:-$(basename "$SCRIPT_DIR").sh}"
export CLAUDE_MODEL="${CLAUDE_MODEL:-opus}"
export KDA_HARNESS_ROOT="${KDA_HARNESS_ROOT:-/home/qinhaiyan/Kernel-Harness}"
TASK_REL="${SCRIPT_DIR#"$REPO_ROOT"/}"
exec "$REPO_ROOT/llm/scripts/launch_kda_kernel_task.sh" "$TASK_REL" "$@"
