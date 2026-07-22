#!/usr/bin/env bash
# Build the SGLang-pinned DeepEP source into an isolated wheel/PYTHONPATH
# overlay.  This script never installs into the Python environment and never
# removes or overwrites a previous build.
set -euo pipefail

readonly DEEPEP_REMOTE="https://github.com/deepseek-ai/DeepEP.git"
readonly DEEPEP_COMMIT="9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee"
readonly DEFAULT_CUDA_SDK_VERSION="13.2.1"
readonly DEFAULT_TORCH_VERSION="2.11.0+cu130"
readonly DEFAULT_TORCH_CUDA_VERSION="13.0"
readonly DEFAULT_NVSHMEM_VERSION="3.4.5"
readonly DEFAULT_LIBIBVERBS_VERSION="50.0-2ubuntu0.2"
readonly DEFAULT_LIBIBVERBS_DEB_SHA256="fb409dc756c1697a83683e43a3ca78cb9eabbc24605391808252b8d8bedf54fc"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Build the SGLang-pinned DeepEP revision without modifying a venv.

  SGLANG_ROOT=/path/to/isolated/sglang \
    serving_native/tools/build_deepep_overlay.sh

The safe default SGLANG_ROOT is the `sglang` worktree beside this
`kernel-harness` worktree.  Outputs are immutable and partitioned by role:

  <SGLANG_ROOT>/build/deepep-overlays/{stock,candidate}/<build-id>/

Important environment variables:
  DEEPEP_BUILD_ROLE       stock (default) or candidate
  DEEPEP_PATCH            required unified diff for candidate; forbidden for stock
  DEEPEP_BUILD_ID         select a new output directory (existing paths fail)
  HARNESS_PYTHON          build Python; defaults to kernel-harness/.venv/bin/python
  CUDA_HOME               toolkit root; defaults to /usr/local/cuda
  MAX_JOBS                compiler parallelism; defaults to 16
  DEEPEP_EXPECTED_WHEEL_SHA256
                          optional bit-for-bit wheel check

The build is intentionally pinned to TORCH_CUDA_ARCH_LIST=10.0 (B200/sm_100),
NVSHMEM package discovery, CUDA 13.2.1, Torch 2.11.0+cu130, NVSHMEM 3.4.5,
and libibverbs-dev 50.0-2ubuntu0.2.  Override the DEEPEP_EXPECTED_* variables
only to establish and record a different audited stack.

Do not source an overlay into the process used for the other A/B arm.  Launch
stock and candidate measurements as separate fresh processes.
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  usage
  exit 0
fi
[[ $# -eq 0 ]] || die "unexpected arguments (use --help)"

for command_name in apt-get c++ dpkg-deb git readelf sha256sum; do
  command -v "$command_name" >/dev/null 2>&1 \
    || die "required command is missing: $command_name"
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
HARNESS_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
DEFAULT_SGLANG_ROOT="$(dirname "$HARNESS_ROOT")/sglang"
SGLANG_ROOT="${SGLANG_ROOT:-$DEFAULT_SGLANG_ROOT}"
[[ -d "$SGLANG_ROOT" ]] || die "SGLANG_ROOT is not a directory: $SGLANG_ROOT"
SGLANG_ROOT="$(cd "$SGLANG_ROOT" && pwd -P)"

[[ -f "$SGLANG_ROOT/docker/Dockerfile" ]] \
  || die "SGLANG_ROOT lacks docker/Dockerfile: $SGLANG_ROOT"
[[ -f "$SGLANG_ROOT/scripts/ci/cuda/ci_install_deepep.sh" ]] \
  || die "SGLANG_ROOT lacks the DeepEP CI installer: $SGLANG_ROOT"
[[ -d "$SGLANG_ROOT/python/sglang" ]] \
  || die "SGLANG_ROOT lacks python/sglang: $SGLANG_ROOT"

docker_pin="$({
  sed -n 's/^ARG DEEPEP_COMMIT=//p' "$SGLANG_ROOT/docker/Dockerfile"
} | head -n 1)"
[[ "$docker_pin" == "$DEEPEP_COMMIT" ]] \
  || die "SGLang Docker DeepEP pin is ${docker_pin:-missing}, expected $DEEPEP_COMMIT"
grep -Fq "git checkout $DEEPEP_COMMIT" \
  "$SGLANG_ROOT/scripts/ci/cuda/ci_install_deepep.sh" \
  || die "SGLang CI installer does not pin DeepEP $DEEPEP_COMMIT"

HARNESS_PYTHON="${HARNESS_PYTHON:-$HARNESS_ROOT/.venv/bin/python}"
[[ -x "$HARNESS_PYTHON" ]] \
  || die "build Python is not executable: $HARNESS_PYTHON (set HARNESS_PYTHON)"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
[[ -x "$CUDA_HOME/bin/nvcc" ]] || die "nvcc is missing under CUDA_HOME: $CUDA_HOME"
[[ -f "$CUDA_HOME/version.json" ]] \
  || die "CUDA version.json is missing under CUDA_HOME: $CUDA_HOME"
[[ -f "$CUDA_HOME/include/cccl/cuda/__cccl_config" ]] \
  || die "CUDA 13 CCCL include root is incomplete: $CUDA_HOME/include/cccl"

TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.0}"
[[ "$TORCH_CUDA_ARCH_LIST" == "10.0" ]] \
  || die "this B200 build helper requires TORCH_CUDA_ARCH_LIST=10.0"
MAX_JOBS="${MAX_JOBS:-16}"
[[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || die "MAX_JOBS must be a positive integer"

EXPECTED_CUDA_SDK_VERSION="${DEEPEP_EXPECTED_CUDA_SDK_VERSION:-$DEFAULT_CUDA_SDK_VERSION}"
EXPECTED_TORCH_VERSION="${DEEPEP_EXPECTED_TORCH_VERSION:-$DEFAULT_TORCH_VERSION}"
EXPECTED_TORCH_CUDA_VERSION="${DEEPEP_EXPECTED_TORCH_CUDA_VERSION:-$DEFAULT_TORCH_CUDA_VERSION}"
EXPECTED_NVSHMEM_VERSION="${DEEPEP_EXPECTED_NVSHMEM_VERSION:-$DEFAULT_NVSHMEM_VERSION}"
LIBIBVERBS_VERSION="${DEEPEP_LIBIBVERBS_VERSION:-$DEFAULT_LIBIBVERBS_VERSION}"
LIBIBVERBS_DEB_SHA256="${DEEPEP_LIBIBVERBS_DEB_SHA256:-$DEFAULT_LIBIBVERBS_DEB_SHA256}"

# Inspect metadata without importing torch, deep_ep, or the CUDA extension.
stack_lines="$(
  env -u NVSHMEM_DIR PYTHONNOUSERSITE=1 PYTHONPATH= \
    "$HARNESS_PYTHON" - "$CUDA_HOME/version.json" <<'PY'
import ast
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

cuda_version_file = Path(sys.argv[1])
cuda_sdk = json.loads(cuda_version_file.read_text())["cuda"]["version"]

torch_spec = importlib.util.find_spec("torch")
if torch_spec is None or not torch_spec.submodule_search_locations:
    raise SystemExit("torch package is not discoverable")
torch_root = Path(next(iter(torch_spec.submodule_search_locations)))
tree = ast.parse((torch_root / "version.py").read_text())
torch_cuda = None
torch_version = None
for node in tree.body:
    target = None
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
    elif isinstance(node, ast.AnnAssign):
        target = node.target
    if isinstance(target, ast.Name) and target.id == "cuda":
        torch_cuda = ast.literal_eval(node.value)
    if isinstance(target, ast.Name) and target.id == "__version__":
        torch_version = ast.literal_eval(node.value)
if not torch_cuda or not torch_version:
    raise SystemExit("torch version.py lacks __version__ or CUDA build version")

nvshmem_spec = importlib.util.find_spec("nvidia.nvshmem")
if nvshmem_spec is None or not nvshmem_spec.submodule_search_locations:
    raise SystemExit("nvidia.nvshmem package is not discoverable")
nvshmem_root = Path(next(iter(nvshmem_spec.submodule_search_locations))).absolute()

print(sys.version.split()[0])
print(torch_version)
print(torch_cuda)
print(torch_root.absolute())
print(importlib.metadata.version("nvidia-nvshmem-cu13"))
print(nvshmem_root)
print(cuda_sdk)
PY
)" || die "failed to inspect Python/CUDA package metadata"
mapfile -t stack_values <<<"$stack_lines"
[[ ${#stack_values[@]} -eq 7 ]] || die "unexpected stack metadata output"
PYTHON_VERSION="${stack_values[0]}"
TORCH_VERSION="${stack_values[1]}"
TORCH_CUDA_VERSION="${stack_values[2]}"
TORCH_ROOT="${stack_values[3]}"
NVSHMEM_VERSION="${stack_values[4]}"
NVSHMEM_ROOT="${stack_values[5]}"
CUDA_SDK_VERSION="${stack_values[6]}"

[[ "$CUDA_SDK_VERSION" == "$EXPECTED_CUDA_SDK_VERSION" ]] \
  || die "CUDA SDK is $CUDA_SDK_VERSION, expected $EXPECTED_CUDA_SDK_VERSION"
[[ "$TORCH_VERSION" == "$EXPECTED_TORCH_VERSION" ]] \
  || die "Torch is $TORCH_VERSION, expected $EXPECTED_TORCH_VERSION"
[[ "$TORCH_CUDA_VERSION" == "$EXPECTED_TORCH_CUDA_VERSION" ]] \
  || die "Torch CUDA build is $TORCH_CUDA_VERSION, expected $EXPECTED_TORCH_CUDA_VERSION"
[[ "$NVSHMEM_VERSION" == "$EXPECTED_NVSHMEM_VERSION" ]] \
  || die "NVSHMEM is $NVSHMEM_VERSION, expected $EXPECTED_NVSHMEM_VERSION"
[[ -f "$NVSHMEM_ROOT/include/nvshmem.h" ]] \
  || die "NVSHMEM headers are missing: $NVSHMEM_ROOT"
[[ -f "$NVSHMEM_ROOT/lib/libnvshmem_device.a" ]] \
  || die "NVSHMEM device archive is missing: $NVSHMEM_ROOT"

shopt -s nullglob
nvshmem_host_libraries=("$NVSHMEM_ROOT"/lib/libnvshmem_host.so.*)
shopt -u nullglob
[[ ${#nvshmem_host_libraries[@]} -eq 1 ]] \
  || die "expected exactly one versioned NVSHMEM host library under $NVSHMEM_ROOT/lib"
NVSHMEM_HOST_LIBRARY="${nvshmem_host_libraries[0]}"
NVSHMEM_HOST_SONAME="$(basename "$NVSHMEM_HOST_LIBRARY")"

# NVSHMEM_DIR must stay unset: pinned setup.py then selects the available
# versioned host soname.  An explicit directory asks it to link the absent
# unversioned libnvshmem_host.so on this stack.
[[ -z "${NVSHMEM_DIR+x}" ]] \
  || die "NVSHMEM_DIR must be unset so pinned setup.py selects $NVSHMEM_HOST_SONAME"

BUILD_ROLE="${DEEPEP_BUILD_ROLE:-stock}"
[[ "$BUILD_ROLE" == "stock" || "$BUILD_ROLE" == "candidate" ]] \
  || die "DEEPEP_BUILD_ROLE must be stock or candidate"

PATCH_PATH="${DEEPEP_PATCH:-}"
PATCH_SHA256=""
if [[ "$BUILD_ROLE" == "stock" ]]; then
  [[ -z "$PATCH_PATH" ]] || die "DEEPEP_PATCH is forbidden for the stock build"
else
  [[ -n "$PATCH_PATH" ]] || die "DEEPEP_PATCH is required for a candidate build"
  [[ -f "$PATCH_PATH" ]] || die "candidate patch is not a file: $PATCH_PATH"
  PATCH_PATH="$(cd "$(dirname "$PATCH_PATH")" && pwd -P)/$(basename "$PATCH_PATH")"
  PATCH_SHA256="$(sha256sum "$PATCH_PATH" | awk '{print $1}')"
fi

PYTHON_TAG="$(
  env PYTHONNOUSERSITE=1 PYTHONPATH= "$HARNESS_PYTHON" - <<'PY'
import sys
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)"
short_commit="${DEEPEP_COMMIT:0:12}"
if [[ "$BUILD_ROLE" == "stock" ]]; then
  DEFAULT_BUILD_ID="${short_commit}-sm100-${PYTHON_TAG}"
else
  DEFAULT_BUILD_ID="${short_commit}-${PATCH_SHA256:0:12}-sm100-${PYTHON_TAG}"
fi
BUILD_ID="${DEEPEP_BUILD_ID:-$DEFAULT_BUILD_ID}"
[[ "$BUILD_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] \
  || die "DEEPEP_BUILD_ID contains unsafe characters: $BUILD_ID"

ARTIFACT_ROOT="${DEEPEP_ARTIFACT_ROOT:-$SGLANG_ROOT/build/deepep-overlays}"
RUN_ROOT="$ARTIFACT_ROOT/$BUILD_ROLE/$BUILD_ID"
[[ ! -e "$RUN_ROOT" ]] \
  || die "build output already exists; use a new DEEPEP_BUILD_ID: $RUN_ROOT"

SOURCE_ROOT="$RUN_ROOT/source"
SYSROOT_ROOT="$RUN_ROOT/sysroot"
DEB_ROOT="$RUN_ROOT/debs"
WHEEL_ROOT="$RUN_ROOT/wheel"
OVERLAY_ROOT="$RUN_ROOT/overlay"
PROVENANCE_PATH="$RUN_ROOT/provenance.json"
OVERLAY_ENV_PATH="$RUN_ROOT/overlay.env"
mkdir -p "$SOURCE_ROOT" "$SYSROOT_ROOT" "$DEB_ROOT" "$WHEEL_ROOT" "$OVERLAY_ROOT"

git -C "$SOURCE_ROOT" init -q
git -C "$SOURCE_ROOT" remote add origin "$DEEPEP_REMOTE"
git -C "$SOURCE_ROOT" fetch -q --depth 1 origin "$DEEPEP_COMMIT"
git -C "$SOURCE_ROOT" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$SOURCE_ROOT" rev-parse HEAD)" == "$DEEPEP_COMMIT" ]] \
  || die "DeepEP checkout did not resolve to the pinned commit"

if [[ "$BUILD_ROLE" == "candidate" ]]; then
  git -C "$SOURCE_ROOT" apply --check "$PATCH_PATH"
  git -C "$SOURCE_ROOT" apply --index "$PATCH_PATH"
  git -C "$SOURCE_ROOT" diff --cached --quiet \
    && die "candidate patch produced no indexed source change"
  git -C "$SOURCE_ROOT" diff --cached --check
  cp --no-clobber "$PATCH_PATH" "$RUN_ROOT/candidate.patch"
else
  git -C "$SOURCE_ROOT" diff --quiet \
    || die "stock DeepEP checkout has tracked source changes"
fi

(cd "$DEB_ROOT" && apt-get download "libibverbs-dev=$LIBIBVERBS_VERSION")
shopt -s nullglob
deb_files=("$DEB_ROOT"/libibverbs-dev_*.deb)
shopt -u nullglob
[[ ${#deb_files[@]} -eq 1 ]] || die "expected exactly one downloaded libibverbs-dev package"
LIBIBVERBS_DEB="${deb_files[0]}"
[[ "$(dpkg-deb -f "$LIBIBVERBS_DEB" Package)" == "libibverbs-dev" ]] \
  || die "downloaded sysroot package has the wrong name"
[[ "$(dpkg-deb -f "$LIBIBVERBS_DEB" Version)" == "$LIBIBVERBS_VERSION" ]] \
  || die "downloaded sysroot package has the wrong version"
[[ "$(dpkg-deb -f "$LIBIBVERBS_DEB" Architecture)" == "amd64" ]] \
  || die "downloaded sysroot package is not amd64"
ACTUAL_LIBIBVERBS_DEB_SHA256="$(sha256sum "$LIBIBVERBS_DEB" | awk '{print $1}')"
[[ "$ACTUAL_LIBIBVERBS_DEB_SHA256" == "$LIBIBVERBS_DEB_SHA256" ]] \
  || die "libibverbs-dev package SHA256 does not match the audited package"
dpkg-deb -x "$LIBIBVERBS_DEB" "$SYSROOT_ROOT"
SYSROOT_INCLUDE="$SYSROOT_ROOT/usr/include"
[[ -f "$SYSROOT_INCLUDE/infiniband/mlx5dv.h" ]] \
  || die "libibverbs header sysroot lacks infiniband/mlx5dv.h"

BUILD_CPATH="$CUDA_HOME/include/cccl:$SYSROOT_INCLUDE"
NVCC_VERSION="$($CUDA_HOME/bin/nvcc --version | tail -n 1)"
CXX_VERSION="$(c++ --version | head -n 1)"

echo "=== DeepEP isolated $BUILD_ROLE build ==="
echo "SGLang:  $SGLANG_ROOT"
echo "DeepEP:  $DEEPEP_COMMIT"
echo "Python:  $HARNESS_PYTHON ($PYTHON_VERSION)"
echo "CUDA:    $CUDA_HOME ($CUDA_SDK_VERSION)"
echo "Torch:   $TORCH_VERSION (CUDA $TORCH_CUDA_VERSION)"
echo "NVSHMEM: $NVSHMEM_ROOT ($NVSHMEM_VERSION; $NVSHMEM_HOST_SONAME)"
echo "CPATH:   $BUILD_CPATH"
echo "Output:  $RUN_ROOT"

(
  cd "$SOURCE_ROOT"
  env -u NVSHMEM_DIR -u CPLUS_INCLUDE_PATH -u C_INCLUDE_PATH \
    CUDA_HOME="$CUDA_HOME" \
    TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" \
    MAX_JOBS="$MAX_JOBS" \
    CPATH="$BUILD_CPATH" \
    PYTHONNOUSERSITE=1 \
    PYTHONPATH= \
    "$HARNESS_PYTHON" setup.py bdist_wheel --dist-dir "$WHEEL_ROOT"
)

shopt -s nullglob
wheels=("$WHEEL_ROOT"/deep_ep-*.whl)
shopt -u nullglob
[[ ${#wheels[@]} -eq 1 ]] || die "build did not produce exactly one deep_ep wheel"
WHEEL_PATH="${wheels[0]}"
WHEEL_SHA256="$(sha256sum "$WHEEL_PATH" | awk '{print $1}')"
if [[ -n "${DEEPEP_EXPECTED_WHEEL_SHA256:-}" ]]; then
  [[ "$WHEEL_SHA256" == "$DEEPEP_EXPECTED_WHEEL_SHA256" ]] \
    || die "wheel SHA256 is $WHEEL_SHA256, expected $DEEPEP_EXPECTED_WHEEL_SHA256"
fi

env -u NVSHMEM_DIR PYTHONNOUSERSITE=1 PYTHONPATH= \
  "$HARNESS_PYTHON" -m pip install \
  --disable-pip-version-check --no-compile --no-deps \
  --target "$OVERLAY_ROOT" "$WHEEL_PATH"

[[ -f "$OVERLAY_ROOT/deep_ep/__init__.py" ]] \
  || die "overlay lacks the deep_ep Python package"
shopt -s nullglob
extensions=("$OVERLAY_ROOT"/deep_ep_cpp*.so)
shopt -u nullglob
[[ ${#extensions[@]} -eq 1 ]] || die "overlay does not contain exactly one deep_ep_cpp extension"
EXTENSION_PATH="${extensions[0]}"
EXTENSION_SHA256="$(sha256sum "$EXTENSION_PATH" | awk '{print $1}')"
EXTENSION_DYNAMIC_SECTION="$(readelf -d "$EXTENSION_PATH")"
grep -Fq "Shared library: [$NVSHMEM_HOST_SONAME]" <<<"$EXTENSION_DYNAMIC_SECTION" \
  || die "extension does not depend on the discovered versioned NVSHMEM host library"

CCCL_HEADER_SHA256="$(sha256sum "$CUDA_HOME/include/cccl/cuda/__cccl_config" | awk '{print $1}')"
SYSROOT_HEADER_SHA256="$(sha256sum "$SYSROOT_INCLUDE/infiniband/mlx5dv.h" | awk '{print $1}')"
NVSHMEM_HOST_SHA256="$(sha256sum "$NVSHMEM_HOST_LIBRARY" | awk '{print $1}')"
NVSHMEM_DEVICE_SHA256="$(sha256sum "$NVSHMEM_ROOT/lib/libnvshmem_device.a" | awk '{print $1}')"
SGLANG_HEAD="$(git -C "$SGLANG_ROOT" rev-parse HEAD)"
HARNESS_HEAD="$(git -C "$HARNESS_ROOT" rev-parse HEAD)"
SOURCE_STATUS="$(git -C "$SOURCE_ROOT" status --porcelain --untracked-files=all)"

export DEEPEP_PROV_RUN_ROOT="$RUN_ROOT"
export DEEPEP_PROV_ROLE="$BUILD_ROLE"
export DEEPEP_PROV_REMOTE="$DEEPEP_REMOTE"
export DEEPEP_PROV_COMMIT="$DEEPEP_COMMIT"
export DEEPEP_PROV_PATCH_SHA256="$PATCH_SHA256"
export DEEPEP_PROV_SOURCE_STATUS="$SOURCE_STATUS"
export DEEPEP_PROV_SGLANG_ROOT="$SGLANG_ROOT"
export DEEPEP_PROV_SGLANG_HEAD="$SGLANG_HEAD"
export DEEPEP_PROV_HARNESS_ROOT="$HARNESS_ROOT"
export DEEPEP_PROV_HARNESS_HEAD="$HARNESS_HEAD"
export DEEPEP_PROV_PYTHON="$HARNESS_PYTHON"
export DEEPEP_PROV_PYTHON_VERSION="$PYTHON_VERSION"
export DEEPEP_PROV_TORCH_ROOT="$TORCH_ROOT"
export DEEPEP_PROV_TORCH_VERSION="$TORCH_VERSION"
export DEEPEP_PROV_TORCH_CUDA="$TORCH_CUDA_VERSION"
export DEEPEP_PROV_CUDA_HOME="$CUDA_HOME"
export DEEPEP_PROV_CUDA_HOME_RESOLVED="$(readlink -f "$CUDA_HOME")"
export DEEPEP_PROV_CUDA_SDK="$CUDA_SDK_VERSION"
export DEEPEP_PROV_NVCC_VERSION="$NVCC_VERSION"
export DEEPEP_PROV_CXX_VERSION="$CXX_VERSION"
export DEEPEP_PROV_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"
export DEEPEP_PROV_MAX_JOBS="$MAX_JOBS"
export DEEPEP_PROV_CPATH="$BUILD_CPATH"
export DEEPEP_PROV_CCCL_SHA256="$CCCL_HEADER_SHA256"
export DEEPEP_PROV_NVSHMEM_ROOT="$NVSHMEM_ROOT"
export DEEPEP_PROV_NVSHMEM_VERSION="$NVSHMEM_VERSION"
export DEEPEP_PROV_NVSHMEM_SONAME="$NVSHMEM_HOST_SONAME"
export DEEPEP_PROV_NVSHMEM_HOST_SHA256="$NVSHMEM_HOST_SHA256"
export DEEPEP_PROV_NVSHMEM_DEVICE_SHA256="$NVSHMEM_DEVICE_SHA256"
export DEEPEP_PROV_SYSROOT="$SYSROOT_ROOT"
export DEEPEP_PROV_SYSROOT_HEADER_SHA256="$SYSROOT_HEADER_SHA256"
export DEEPEP_PROV_LIBIBVERBS_VERSION="$LIBIBVERBS_VERSION"
export DEEPEP_PROV_LIBIBVERBS_DEB_SHA256="$ACTUAL_LIBIBVERBS_DEB_SHA256"
export DEEPEP_PROV_WHEEL="$WHEEL_PATH"
export DEEPEP_PROV_WHEEL_SHA256="$WHEEL_SHA256"
export DEEPEP_PROV_OVERLAY="$OVERLAY_ROOT"
export DEEPEP_PROV_EXTENSION="$EXTENSION_PATH"
export DEEPEP_PROV_EXTENSION_SHA256="$EXTENSION_SHA256"

env -u NVSHMEM_DIR PYTHONNOUSERSITE=1 PYTHONPATH= \
  "$HARNESS_PYTHON" - "$PROVENANCE_PATH" <<'PY'
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

e = os.environ

def git_status(root):
    output = subprocess.check_output(
        ["git", "-C", root, "status", "--porcelain"], text=True
    ).splitlines()
    return output

record = {
    "schema": "deepep-overlay-provenance-v1",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "role": e["DEEPEP_PROV_ROLE"],
    "source": {
        "remote": e["DEEPEP_PROV_REMOTE"],
        "base_commit": e["DEEPEP_PROV_COMMIT"],
        "patch_sha256": e["DEEPEP_PROV_PATCH_SHA256"] or None,
        "tracked_status": e["DEEPEP_PROV_SOURCE_STATUS"].splitlines(),
    },
    "repositories": {
        "sglang": {
            "root": e["DEEPEP_PROV_SGLANG_ROOT"],
            "head": e["DEEPEP_PROV_SGLANG_HEAD"],
            "status": git_status(e["DEEPEP_PROV_SGLANG_ROOT"]),
        },
        "kernel_harness": {
            "root": e["DEEPEP_PROV_HARNESS_ROOT"],
            "head": e["DEEPEP_PROV_HARNESS_HEAD"],
            "status": git_status(e["DEEPEP_PROV_HARNESS_ROOT"]),
        },
    },
    "build": {
        "python": e["DEEPEP_PROV_PYTHON"],
        "python_version": e["DEEPEP_PROV_PYTHON_VERSION"],
        "torch_root": e["DEEPEP_PROV_TORCH_ROOT"],
        "torch_version": e["DEEPEP_PROV_TORCH_VERSION"],
        "torch_cuda_version": e["DEEPEP_PROV_TORCH_CUDA"],
        "cuda_home": e["DEEPEP_PROV_CUDA_HOME"],
        "cuda_home_resolved": e["DEEPEP_PROV_CUDA_HOME_RESOLVED"],
        "cuda_sdk_version": e["DEEPEP_PROV_CUDA_SDK"],
        "nvcc_version_line": e["DEEPEP_PROV_NVCC_VERSION"],
        "cxx_version_line": e["DEEPEP_PROV_CXX_VERSION"],
        "torch_cuda_arch_list": e["DEEPEP_PROV_ARCH_LIST"],
        "max_jobs": int(e["DEEPEP_PROV_MAX_JOBS"]),
        "cpath": e["DEEPEP_PROV_CPATH"],
        "cccl_config_sha256": e["DEEPEP_PROV_CCCL_SHA256"],
        "nvshmem_dir_env": None,
        "nvshmem_discovery": {
            "root": e["DEEPEP_PROV_NVSHMEM_ROOT"],
            "package_version": e["DEEPEP_PROV_NVSHMEM_VERSION"],
            "host_soname": e["DEEPEP_PROV_NVSHMEM_SONAME"],
            "host_library_sha256": e["DEEPEP_PROV_NVSHMEM_HOST_SHA256"],
            "device_archive_sha256": e["DEEPEP_PROV_NVSHMEM_DEVICE_SHA256"],
        },
        "header_sysroot": {
            "root": e["DEEPEP_PROV_SYSROOT"],
            "libibverbs_dev_version": e["DEEPEP_PROV_LIBIBVERBS_VERSION"],
            "deb_sha256": e["DEEPEP_PROV_LIBIBVERBS_DEB_SHA256"],
            "mlx5dv_h_sha256": e["DEEPEP_PROV_SYSROOT_HEADER_SHA256"],
        },
    },
    "artifacts": {
        "run_root": e["DEEPEP_PROV_RUN_ROOT"],
        "wheel": e["DEEPEP_PROV_WHEEL"],
        "wheel_sha256": e["DEEPEP_PROV_WHEEL_SHA256"],
        "overlay": e["DEEPEP_PROV_OVERLAY"],
        "extension": e["DEEPEP_PROV_EXTENSION"],
        "extension_sha256": e["DEEPEP_PROV_EXTENSION_SHA256"],
    },
    "isolation": {
        "venv_modified": False,
        "overlay_requires_explicit_pythonpath": True,
        "stock_and_candidate_require_fresh_processes": True,
    },
    "runtime_validation": None,
}
Path(sys.argv[1]).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
PY

export DEEPEP_PROV_METADATA_PATH="$OVERLAY_ROOT/deepep_overlay_metadata.json"
env -u NVSHMEM_DIR PYTHONNOUSERSITE=1 PYTHONPATH= \
  "$HARNESS_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

e = os.environ
record = {
    "schema": "deepep-overlay-metadata-v1",
    "role": e["DEEPEP_PROV_ROLE"],
    "base_commit": e["DEEPEP_PROV_COMMIT"],
    "patch_sha256": e["DEEPEP_PROV_PATCH_SHA256"] or None,
    "extension_sha256": e["DEEPEP_PROV_EXTENSION_SHA256"],
    "provenance_path": e["DEEPEP_PROV_RUN_ROOT"] + "/provenance.json",
}
Path(e["DEEPEP_PROV_METADATA_PATH"]).write_text(
    json.dumps(record, indent=2, sort_keys=True) + "\n"
)
PY

{
  echo "# Source only in a fresh process for the $BUILD_ROLE arm."
  printf 'export DEEPEP_OVERLAY=%q\n' "$OVERLAY_ROOT"
  printf 'export DEEPEP_OVERLAY_ROLE=%q\n' "$BUILD_ROLE"
  printf 'export DEEPEP_OVERLAY_EXTENSION_SHA256=%q\n' "$EXTENSION_SHA256"
  printf 'export DEEPEP_OVERLAY_PROVENANCE=%q\n' "$PROVENANCE_PATH"
  printf 'export PYTHONPATH=%q${PYTHONPATH:+:${PYTHONPATH}}\n' "$OVERLAY_ROOT"
} >"$OVERLAY_ENV_PATH"

echo "=== isolated overlay ready ==="
echo "wheel:      $WHEEL_PATH"
echo "sha256:     $WHEEL_SHA256"
echo "overlay:    $OVERLAY_ROOT"
echo "provenance: $PROVENANCE_PATH"
echo "environment:$OVERLAY_ENV_PATH"
echo "Keep the opposite A/B arm in a fresh process without this overlay."
