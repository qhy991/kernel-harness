#!/usr/bin/env bash
#
# Build the task-local DeepGEMM carrying the scoped decode o_proj `bn64` layout
# bit, and stage it as a `deep_gemm_experimental` overlay package.
#
# The installed `deep_gemm` in site-packages is NEVER touched: glm52_opt imports
# the overlay as a separate module and only for the `bn64` schedule; every other
# arm keeps calling the installed package.
#
# Costs ~2.7 MB of disk. The cutlass/fmt submodules of this worktree are not
# checked out, and copying them would cost ~160 MB on a host sitting at its disk
# floor, so both they and the JIT include tree are symlinked from an existing
# read-only checkout.
#
# Usage:  bash serving_native/build_o_proj_bn64_overlay.sh
set -euo pipefail

RUN_ROOT=/home/qinhaiyan/glm52-hotspot-goal-runs
WT="$RUN_ROOT/worktrees/o-proj-decode/deepgemm"
CACHE="$RUN_ROOT/cache/o_proj_decode_r2"
# Read-only donor for the cutlass/fmt include trees (never written to).
REF=/home/qinhaiyan/DeepGEMM-GLM52/third-party
PYTHON=/home/qinhaiyan/miniconda3/envs/sglang/bin/python

ROOT="$CACHE/dgfork"
PKG="$CACHE/overlay/deep_gemm"

for p in "$WT/csrc/tvm_ffi_api.cpp" "$REF/cutlass/include/cute" "$REF/fmt/include/fmt"; do
    [[ -e "$p" ]] || { echo "missing prerequisite: $p" >&2; exit 1; }
done

echo "--- staging build root (symlinks only) ---"
rm -rf "$ROOT"; mkdir -p "$ROOT/third-party" "$PKG"
ln -s "$WT/csrc"          "$ROOT/csrc"
ln -s "$WT/deep_gemm"     "$ROOT/deep_gemm"
ln -s "$WT/sgl_deep_gemm" "$ROOT/sgl_deep_gemm"
ln -s "$REF/cutlass"      "$ROOT/third-party/cutlass"
ln -s "$REF/fmt"          "$ROOT/third-party/fmt"

echo "--- compiling _C.so (single TU, CPU-only; no GPU lease needed) ---"
ROOT_DIR="$ROOT" PKG_DIR="$PKG" CUDA_VISIBLE_DEVICES="" "$PYTHON" -u - <<'PY'
import importlib.util, os, shutil, subprocess, sys, sysconfig
root_dir, pkg_dir = os.environ['ROOT_DIR'], os.environ['PKG_DIR']
sys.path.insert(0, root_dir)
_orig = subprocess.run
def _streamed(*a, **k):
    cmd = k.get('args') if 'args' in k else (a[0] if a else None)
    if isinstance(cmd, (list, tuple)) and cmd and 'ninja' in str(cmd[0]):
        k.pop('capture_output', None); k['stdout'] = None; k['stderr'] = None
    return _orig(*a, **k)
subprocess.run = _streamed
import torch, tvm_ffi.cpp
sp = importlib.util.spec_from_file_location(
    'h', os.path.join(root_dir, 'sgl_deep_gemm', 'cuda_helpers.py'))
mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
cuda_home = mod.find_cuda_home()
os.environ.setdefault('TVM_FFI_CUDA_ARCH_LIST', mod.get_cuda_arch())
td = os.path.dirname(torch.__file__)
inc = [f'{cuda_home}/include', sysconfig.get_path('include'),
       os.path.join(td, 'include'),
       os.path.join(td, 'include', 'torch', 'csrc', 'api', 'include'),
       os.path.join(root_dir, 'deep_gemm', 'include'),
       os.path.join(root_dir, 'third-party', 'cutlass', 'include'),
       os.path.join(root_dir, 'third-party', 'fmt', 'include')]
if os.path.exists(f'{cuda_home}/include/cccl'):
    inc.append(f'{cuda_home}/include/cccl')
lib = tvm_ffi.cpp.build(
    name='_C', cpp_files=[os.path.join(root_dir, 'csrc', 'tvm_ffi_api.cpp')],
    extra_cflags=['-std=c++17', '-O3', '-fPIC', '-Wno-psabi',
                  '-Wno-deprecated-declarations',
                  f'-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}'],
    extra_ldflags=[f'-L{cuda_home}/lib64', f'-L{os.path.join(td, "lib")}',
                   '-lcudart', '-lnvrtc', '-lcublasLt', '-lcublas',
                   '-ltorch', '-ltorch_cpu', '-lc10', '-lc10_cuda', '-ltorch_cuda'],
    extra_include_paths=inc,
    build_directory=os.path.join(pkg_dir, '_C_build'))
tgt = os.path.join(pkg_dir, '_C.so')
if os.path.exists(tgt): os.remove(tgt)
shutil.copy2(lib, tgt)
print('built', tgt, os.path.getsize(tgt), 'bytes')
PY

echo "--- staging overlay package ---"
cp "$WT/sgl_deep_gemm/__init__.py" "$WT/sgl_deep_gemm/cuda_helpers.py" "$PKG/"
tr -d '[:space:]' < "$WT/sgl_deep_gemm/VERSION" > "$PKG/VERSION"
for sub in utils testing legacy mega; do ln -sfn "$WT/deep_gemm/$sub" "$PKG/$sub"; done
mkdir -p "$PKG/include" "$CACHE/overlay_jit"
# NVRTC include root: this build's deep_gemm headers + cute/cutlass.
ln -sfn "$WT/deep_gemm/include/deep_gemm" "$PKG/include/deep_gemm"
ln -sfn "$REF/cutlass/include/cute"       "$PKG/include/cute"
ln -sfn "$REF/cutlass/include/cutlass"    "$PKG/include/cutlass"

cat > "$CACHE/overlay/manifest.json" <<EOF
{
  "package_dir": "$PKG",
  "jit_cache_dir": "$CACHE/overlay_jit",
  "deepgemm_variant": "oproj-bn64",
  "note": "GLM-5.2 decode o_proj r2: scoped bn64 layout bit on deepgemm@$(git -C "$WT" rev-parse --short HEAD)"
}
EOF

echo "--- done ---"
du -sh "$CACHE/overlay"
