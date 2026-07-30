#!/usr/bin/env bash
# Task-local environment for the round-2 decode o_proj goal.
#
# Every cache DeepGEMM/Triton/torch/nvrtc might write is pinned under this
# task's cache directory so a lease never grows a shared cache (this host runs
# ~15 sibling goals concurrently and sits close to its disk floor), and so the
# JIT artifacts this run compiles are attributable to this run.
#
# Source it; do not exec. CUDA work still goes through with_hotspot_gpu.sh.

GLM52_RUN_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs
GLM52_TASK=o_proj_decode_r2
GLM52_TASK_CACHE="$GLM52_RUN_ROOT/cache/$GLM52_TASK"

mkdir -p \
  "$GLM52_TASK_CACHE/deepgemm" \
  "$GLM52_TASK_CACHE/triton" \
  "$GLM52_TASK_CACHE/torch_ext" \
  "$GLM52_TASK_CACHE/nv" \
  "$GLM52_TASK_CACHE/xdg" \
  "$GLM52_TASK_CACHE/build"

export SGLANG_DG_CACHE_DIR="$GLM52_TASK_CACHE/deepgemm"
export DG_JIT_CACHE_DIR="$GLM52_TASK_CACHE/deepgemm"
export TRITON_CACHE_DIR="$GLM52_TASK_CACHE/triton"
export TORCH_EXTENSIONS_DIR="$GLM52_TASK_CACHE/torch_ext"
export CUDA_CACHE_PATH="$GLM52_TASK_CACHE/nv"
export XDG_CACHE_HOME="$GLM52_TASK_CACHE/xdg"
export GLM52_TASK_BUILD_DIR="$GLM52_TASK_CACHE/build"

# The worktree SGLang under test, never the installed package.
export PYTHONPATH="$GLM52_RUN_ROOT/worktrees/o-proj-decode/sglang/python:${PYTHONPATH:-}"

# The server-wide DeepGEMM precompile enumeration walks thousands of M values;
# round 1 observed it starting a 16k-shape session and eating the disk budget.
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0

# Production decode ABI on Blackwell: packed UE8M0 block scales.
export SGLANG_GLM52_OPT_PROFILE=e2e_candidates
export SGLANG_GLM52_OPT_OPS=o_proj

# Task-local DeepGEMM build carrying the scoped decode o_proj bn64 layout bit.
# Loaded as an overlay module (`deep_gemm_experimental`) beside the installed
# package, which is never modified: the stock arms keep importing `deep_gemm`.
# Built by serving_native/build_o_proj_bn64_overlay.sh.
export SGLANG_GLM52_DEEPGEMM_VARIANT=oproj-bn64
export SGLANG_GLM52_DEEPGEMM_MANIFEST="$GLM52_TASK_CACHE/overlay/manifest.json"
export SGLANG_GLM52_DEEPGEMM_OVERLAY="$GLM52_TASK_CACHE/overlay"
