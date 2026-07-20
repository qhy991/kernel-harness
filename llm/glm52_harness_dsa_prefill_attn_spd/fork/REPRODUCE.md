# Isolated FlashMLA fork — reproduce recipe

The heavy source tree (`fork/src/FlashMLA`, ~221 MB incl. CUTLASS + build objects) is
gitignored. This file is the exact recipe to rebuild it. The fork is loaded ONLY by
`fork_candidate/candidate.py`; it never touches the Harness `.venv`.

## Pins (identical to what sgl-kernel 0.4.4 fetches; see sgl-kernel/cmake/flashmla.cmake)
- FlashMLA: `https://github.com/sgl-project/FlashMLA/archive/05e26647fe840b8baedae486c2d86d5ce4efeb7c.tar.gz`
- CUTLASS:  `https://github.com/NVIDIA/cutlass/archive/147f5673d0c1c3dcf66f78d677fd647e4a020219.tar.gz`
  → extracted into `FlashMLA/csrc/cutlass` (strip-components=1)

## Steps
```bash
mkdir -p fork/src && cd fork/src
curl -sL <FlashMLA tarball> -o fmla.tar.gz && tar xzf fmla.tar.gz && mv FlashMLA-* FlashMLA
curl -sL <CUTLASS tarball>  -o cutlass.tar.gz
mkdir -p FlashMLA/csrc/cutlass && tar xzf cutlass.tar.gz -C FlashMLA/csrc/cutlass --strip-components=1
cd FlashMLA
# build sm100-only, --inplace (so flash_mla/cuda*.so stays in the fork tree)
FLASH_MLA_DISABLE_SM90=1 FLASH_MLA_DISABLE_FP16=1 NVCC_THREADS=16 MAX_JOBS=16 \
  <harness .venv python> setup.py build_ext --inplace
```

## Three required patches (standalone build on CUDA 13 / torch 2.11)
1. **setup.py** — drop `subprocess.run(["git","submodule",...])` (CUTLASS pre-extracted);
   add the CUDA-13 `cccl` include to the HOST compiler args so `api.cpp` (g++) can find
   `<cuda/std/utility>`:
   ```python
   _cccl = os.path.join(CUDA_HOME, "targets", "x86_64-linux", "include", "cccl")
   if os.path.isdir(_cccl): cxx_args += [f"-I{_cccl}"]
   ```
2. **csrc/api/api.cpp** — add the torch pybind11 at::Tensor type_caster + STL marshalling:
   ```cpp
   #include <torch/extension.h>   // at::Tensor <-> THPVariable caster; shares pybind internals
   #include <pybind11/stl.h>      // std::optional<Tensor> / std::vector (None <-> nullopt)
   ```
   Without these the module builds but raises "incompatible function arguments" / the
   `pybind11/stl.h` cast error at call time.

## Verification
- Bit-exact vs stock: `torch.equal(fork_out, stock_out) == True` on M∈{1024,2048,4096}.
- Gate (idle GPU): `run.sh --candidate fork_candidate` → CORRECT, 0.986–0.996× (no free
  lunch; a faithful rebuild is marginally slower than the shipped `.so` due to FlashMLA
  setup.py's `-lineinfo --source-in-ptx`).
