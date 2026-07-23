# Stock DeepEP diagnostic artifact

The four-rank diagnostic imports a CPU-copied, stock DeepEP artifact. This goal
does not patch DeepEP, overwrite the shared environment, or treat this binary
as a candidate.

## Source and artifact chain

- Upstream: `https://github.com/deepseek-ai/DeepEP.git`
- Base commit:
  `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`
- Source patch: none.
- Package version: `deep_ep==1.2.1+9af0e0d`.
- Original wheel:
  `/home/qinhaiyan/glm52-goal-runs/25-deepep_dispatch_combine/sglang/build/DeepEP/dist/deep_ep-1.2.1+9af0e0d-cp312-cp312-linux_x86_64.whl`
- Wheel SHA256:
  `f5bec528e02fddf5b3cc92eca8c672e9575cc88699b5372bc2dcf88090e25088`
- Read-only diagnostic overlay:
  `/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay`
- Imported extension:
  `deep_ep_cpp.cpython-312-x86_64-linux-gnu.so`
- Extension SHA256:
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`
- Overlay `deep_ep/__init__.py` SHA256:
  `14bc5e4bdf184ad3bee7da4b6da70f063c950789d004c092e81bd0fad6aedc13`

The wheel metadata points to that exact original wheel and repeats its SHA.
The EP4 script canonicalizes the overlay, requires exactly one extension, and
rejects any extension hash other than the value above before importing CUDA.
Every result also records the resolved extension and its hash on every rank.

## Build identity inherited from the immutable artifact

- Python 3.12.13.
- Torch `2.11.0+cu130`; Torch CUDA build 13.0.
- CUDA SDK/nvcc 13.2.1 / 13.2.78.
- `TORCH_CUDA_ARCH_LIST=10.0`.
- `MAX_JOBS=16`.
- Stock build command:

```text
CUDA_HOME=/usr/local/cuda
TORCH_CUDA_ARCH_LIST=10.0
MAX_JOBS=16
CPATH=/usr/local/cuda/include/cccl:<isolated-libibverbs-sysroot>/usr/include
<isolated-kernel-harness>/.venv/bin/python setup.py bdist_wheel
```

The imported stock DeepGEMM is version `0.1.4`;
`deep_gemm/_C.so` has SHA256
`0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`,
and `deep_gemm/__init__.py` has SHA256
`243eeaa71fa65cecaddd7298245438cb371ca765d7bf914a9427e132be8d5f26`.

This record exists to make the diagnostic reproducible. It does not authorize
using EP4 data as EP8 production evidence.
