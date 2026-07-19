#!/usr/bin/env bash
# Build DeepGEMM-GLM52 into a commit-partitioned overlay without touching
# Kernel-Harness/.venv site-packages stock sgl-deep-gemm.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORK_ROOT="${DEEPGEMM_GLM52_ROOT:-/home/qinhaiyan/DeepGEMM-GLM52}"
HPYTHON="${HARNESS_PYTHON:-/home/qinhaiyan/Kernel-Harness/.venv/bin/python}"
OVERLAY_ROOT="${FORK_ROOT}/overlays"

if [[ ! -x "$HPYTHON" ]]; then
  echo "ERROR: harness python missing: $HPYTHON" >&2
  exit 1
fi
if [[ ! -d "$FORK_ROOT/.git" ]]; then
  echo "ERROR: fork root missing: $FORK_ROOT" >&2
  exit 1
fi

cd "$FORK_ROOT"
COMMIT="$(git rev-parse HEAD)"
SHORT="$(git rev-parse --short HEAD)"
OVERLAY_DIR="${OVERLAY_ROOT}/${COMMIT}"
SITE_DIR="${OVERLAY_DIR}/site"
PKG_DIR="${SITE_DIR}/deep_gemm_experimental"
JIT_CACHE_DIR="${OVERLAY_DIR}/jit_cache"
MANIFEST_OUT="${OVERLAY_DIR}/provenance.json"
WHEEL_STAGE="${OVERLAY_DIR}/wheel_stage"

echo "=== DeepGEMM-GLM52 overlay build ==="
echo "fork:    $FORK_ROOT"
echo "commit:  $COMMIT"
echo "python:  $HPYTHON"
echo "overlay: $OVERLAY_DIR"

# Never install into the harness venv.
export PYTHONNOUSERSITE=1
unset VIRTUAL_ENV || true

# Stage package via upstream sgl build script, using harness python.
export PATH="$(dirname "$HPYTHON"):$PATH"
rm -rf "${FORK_ROOT}/build" "${FORK_ROOT}/dist"
# build_sgl_deep_gemm.sh uses `which python3`; ensure harness python wins.
mkdir -p "${OVERLAY_DIR}"
(
  cd "$FORK_ROOT"
  # shellcheck disable=SC2094
  PYTHON_EXE="$HPYTHON" bash -c '
    set -euo pipefail
    export PYTHON_EXE
    # Inline the build but force PYTHON_EXE — patch via env in script uses which.
    # Prefer calling the script after putting harness python first on PATH.
    bash ./build_sgl_deep_gemm.sh
  '
)

# Locate staged build package (build/deep_gemm from build_sgl_deep_gemm.sh)
STAGED="${FORK_ROOT}/build/deep_gemm"
if [[ ! -f "${STAGED}/_C.so" ]]; then
  echo "ERROR: staged _C.so missing at ${STAGED}" >&2
  ls -la "${FORK_ROOT}/build" || true
  exit 1
fi

rm -rf "$SITE_DIR" "$WHEEL_STAGE"
mkdir -p "$SITE_DIR" "$JIT_CACHE_DIR" "$WHEEL_STAGE"
cp -a "$STAGED" "$PKG_DIR"

# Preserve wheel artifact if present (audit only; not installed into venv).
if compgen -G "${FORK_ROOT}/dist/sgl_deep_gemm"*.whl > /dev/null \
  || compgen -G "${FORK_ROOT}/dist/sgl"*.whl > /dev/null; then
  cp -a "${FORK_ROOT}/dist/"*.whl "$WHEEL_STAGE/" 2>/dev/null || true
fi

# Write provenance
"$HPYTHON" - "$FORK_ROOT" "$COMMIT" "$OVERLAY_DIR" "$PKG_DIR" "$JIT_CACHE_DIR" "$MANIFEST_OUT" <<'PY'
import json, os, sys, hashlib, torch, platform, subprocess
from pathlib import Path

fork, commit, overlay, pkg, jit, out = sys.argv[1:7]
cso = Path(pkg) / "_C.so"
h = hashlib.sha256(cso.read_bytes()).hexdigest() if cso.exists() else None
info = {
    "remote": "https://github.com/sgl-project/DeepGEMM",
    "tag": "v0.1.4",
    "upstream_commit": "731e7c7a97d269e4b9f482ea18d0e709a948f293",
    "branch": subprocess.check_output(["git", "-C", fork, "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
    "commit": commit,
    "dirty": bool(subprocess.check_output(["git", "-C", fork, "status", "--porcelain"], text=True).strip()),
    "submodules": {
        "third-party/cutlass": subprocess.check_output(
            ["git", "-C", f"{fork}/third-party/cutlass", "rev-parse", "HEAD"], text=True
        ).strip(),
        "third-party/fmt": subprocess.check_output(
            ["git", "-C", f"{fork}/third-party/fmt", "rev-parse", "HEAD"], text=True
        ).strip(),
    },
    "python_exe": sys.executable,
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cxx11_abi": bool(torch.compiled_with_cxx11_abi()),
    "platform": platform.platform(),
    "sgl_version_file": Path(fork, "sgl_deep_gemm/VERSION").read_text().strip(),
    "overlay_dir": overlay,
    "package_dir": pkg,
    "import_name": "deep_gemm_experimental",
    "jit_cache_dir": jit,
    "_C.so_sha256": h,
    "stock_untouched": "/home/qinhaiyan/Kernel-Harness/.venv/lib/python3.12/site-packages/deep_gemm",
}
Path(out).write_text(json.dumps(info, indent=2) + "\n")
# Also refresh shared manifest pointer used by the loader.
shared = Path("/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52/manifest.json")
shared.write_text(json.dumps({
    "active_commit": commit,
    "overlay_dir": overlay,
    "package_dir": pkg,
    "jit_cache_dir": jit,
    "import_name": "deep_gemm_experimental",
    "fork_root": fork,
    "provenance": out,
}, indent=2) + "\n")
print(json.dumps(info, indent=2))
PY

# Symlink "current" for convenience
ln -sfn "$OVERLAY_DIR" "${OVERLAY_ROOT}/current"

echo "=== overlay ready ==="
echo "package: $PKG_DIR"
echo "jit:     $JIT_CACHE_DIR"
echo "manifest:${SCRIPT_DIR}/manifest.json"
ls -la "$PKG_DIR" | head
