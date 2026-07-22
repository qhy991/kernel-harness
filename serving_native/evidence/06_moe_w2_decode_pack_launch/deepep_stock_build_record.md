# Self-contained stock DeepEP build record

This goal uses a CPU-copied stock artifact for EP4 diagnostics. It did not
modify DeepEP source, install a package into the shared venv, or perform an
unlocked GPU import. The locked campaign resolved and imported this exact
extension on all four visible B200 GPUs; that result remains EP4 diagnostic
infrastructure, not EP8 acceptance.

## Source and build identity

- Upstream: `https://github.com/deepseek-ai/DeepEP.git`
- Base commit: `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`
- Source patch: none (stock)
- Python: 3.12.13 from the isolated Kernel-Harness venv
- Torch: `2.11.0+cu130`; Torch CUDA build 13.0
- CUDA SDK/nvcc: 13.2.1 / 13.2.78
- Target: `TORCH_CUDA_ARCH_LIST=10.0` (B200/sm_100 only)
- NVSHMEM: `nvidia-nvshmem-cu13==3.4.5`; `NVSHMEM_DIR` unset
- Header sysroot: `libibverbs-dev=50.0-2ubuntu0.2`
- Parallel build: `MAX_JOBS=16`

The original stock wheel was built from the pinned checkout with:

```text
CUDA_HOME=/usr/local/cuda
TORCH_CUDA_ARCH_LIST=10.0
MAX_JOBS=16
CPATH=/usr/local/cuda/include/cccl:<isolated-libibverbs-sysroot>/usr/include
<isolated-kernel-harness>/.venv/bin/python setup.py bdist_wheel
```

The complete immutable rebuild helper in this worktree is
`serving_native/tools/build_deepep_overlay.sh`. With a new build ID it clones
the same upstream commit, audits the stack, builds a wheel, installs only into
an explicit overlay, and writes `provenance.json` and `overlay.env`:

```text
SGLANG_ROOT=/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang \
  serving_native/tools/build_deepep_overlay.sh
```

## Artifact chain

- Original wheel:
  `/home/qinhaiyan/glm52-goal-runs/25-deepep_dispatch_combine/sglang/build/DeepEP/dist/deep_ep-1.2.1+9af0e0d-cp312-cp312-linux_x86_64.whl`
- Wheel size: 5,597,627 bytes
- Wheel SHA256:
  `f5bec528e02fddf5b3cc92eca8c672e9575cc88699b5372bc2dcf88090e25088`
- Goal-06 CPU-copy overlay:
  `/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/sglang/build/deepep-overlay`
- Goal-06 extension: `deep_ep_cpp.cpython-312-x86_64-linux-gnu.so`
- Extension SHA256:
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`

The campaign canonicalizes this overlay path, requires exactly one extension,
and rejects any extension hash other than the value above before importing it.
The one-process probe at
`/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a/runtime_probe.json`
records the resolved Python module and extension, extension hash, four visible
devices, device-0 identity, and stock config objects. The EP4 schema-3 records
separately record the common binary identity plus four-rank device, stream,
transport, and buffer identities. The strict campaign reducer passed with 24 EP4 records and six
matching Nsight Systems reports; the runtime probe resolved extension SHA256
`3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`.

This dependency is stock diagnostic infrastructure, not a candidate or EP8
artifact. Its source wheel path lives in the separately isolated goal-25
worktree; the copied goal-06 overlay and recorded hashes are the artifacts used
here. If that external wheel disappears, rebuild into a new immutable goal-06
overlay rather than altering the copied one in place.
