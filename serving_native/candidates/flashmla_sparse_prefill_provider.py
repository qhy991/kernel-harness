"""API-v1 provider for exact GLM-5.2 FlashMLA sparse **prefill** variants.

The SGLang ``--dsa-prefill-backend flashmla_kv`` prefill path calls
``flash_mla_with_kvcache(..., is_fp8_kvcache=True, indices=topk)`` -- the same
public entry decode uses -- and therefore lands on the same device kernel,
``sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel``.  Only the
batch extent differs (local extend tokens instead of 16/32).  That is what makes
the accepted decode P1 change ABI-compatible with prefill and portable without a
new mechanism.

Compilation and fixed-buffer allocation happen before any measured callback.
The callback performs one extension call, launching the prefixed upstream V32
main and the unchanged upstream combine on the current PyTorch CUDA stream.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


INFINI_KERNEL_API_VERSION = 1

_DEFAULT_SOURCE = (
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/flashmla-prefill/flashmla"
)
_SOURCE = Path(os.environ.get("GLM52_FLASHMLA_SOURCE", _DEFAULT_SOURCE)).resolve()

_VARIANT = os.environ.get("GLM52_FLASHMLA_PREFILL_VARIANT", "").strip()
_VARIANT_SOURCES = {
    # Control only: byte-identical to upstream, renamed global.  Never a
    # candidate; it exists to supply the same-binary null and to separate
    # provider/workspace cost from kernel effect.
    "identity": "v32_prefill_identity.cu",
    # Identity 1: port of the accepted decode P1 consumer-side scale gather.
    # Measured at prefill and NOT selected -- it is ~2% slower than the variant
    # below at every locked M, because the round trip it relocates is already
    # pipelined once each CTA sweeps ~900 KV blocks, while the relocation adds
    # work to the throughput-critical dequant warpgroup.
    "p1_consumer_scale": "v32_prefill_p1_consumer_scale.cu",
    # Identity 2 and the SELECTED prefill candidate: the decode campaign's
    # b3_b5 composite without the scale-gather relocation.  Rejected at decode
    # (latency-bound, so removing instructions bought nothing); it wins at
    # prefill, where the same kernel runs a long steady-state pipeline and
    # issue pressure -- not an exposed scattered round trip -- is what binds.
    "b3_b5_native_exact": "v32_prefill_b3_b5_native_exact.cu",
}
if _VARIANT not in _VARIANT_SOURCES:
    raise RuntimeError(
        f"unsupported GLM52_FLASHMLA_PREFILL_VARIANT={_VARIANT!r}; "
        f"expected one of {sorted(_VARIANT_SOURCES)}"
    )

_CUDA_SOURCE = _SOURCE / "csrc/glm52_hotspot" / _VARIANT_SOURCES[_VARIANT]
_CPP_SOURCE = _SOURCE / "csrc/glm52_hotspot/api_prefill.cpp"
_COMBINE_SOURCE = _SOURCE / "csrc/smxx/decode/combine/combine.cu"
_BUILD_INPUTS = (_CPP_SOURCE, _CUDA_SOURCE, _COMBINE_SOURCE)
_HASH_INPUTS = _BUILD_INPUTS + (
    _SOURCE / "csrc/sm100/decode/head64/config.h",
    _SOURCE / "csrc/sm100/decode/head64/kernel.cuh",
    _SOURCE / "csrc/sm100/decode/head64/kernel.h",
    _SOURCE / "csrc/sm100/helpers.h",
    _SOURCE / "csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh",
    _SOURCE / "csrc/params.h",
    _SOURCE / "csrc/smxx/decode/combine/combine.h",
)
for _path in _HASH_INPUTS:
    if not _path.is_file():
        raise RuntimeError(f"missing FlashMLA prefill build input: {_path}")

_digest = hashlib.sha256()
for _path in _HASH_INPUTS:
    _digest.update(str(_path.relative_to(_SOURCE)).encode())
    _digest.update(_path.read_bytes())
_BUILD_ID = _digest.hexdigest()
_MODULE_NAME = (
    f"infini_kernel_glm52_flashmla_sparse_prefill_{_VARIANT}_" + _BUILD_ID[:16]
)
def _resolve_cutlass() -> Path:
    """Locate the pinned CUTLASS checkout without spending ~1 GiB of disk.

    ``git worktree add`` does not populate submodules, so this tree's
    ``csrc/cutlass`` is empty while the sibling flashmla-sparse-decode worktree
    already holds the *same pinned commit* (both superprojects record
    147f5673). Initialising a second copy here would push free disk below the
    campaign's 8 GiB floor for zero provenance gain, so the existing checkout is
    reused read-only. The resolved path and its commit are recorded in
    ``PROVIDER_INFO`` and the build id, and a commit mismatch is fatal.
    """
    override = os.environ.get("GLM52_FLASHMLA_CUTLASS", "").strip()
    candidates = [Path(override)] if override else []
    candidates.append(_SOURCE / "csrc/cutlass")
    candidates.append(
        Path(
            "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/"
            "flashmla-sparse-decode/flashmla/csrc/cutlass"
        )
    )
    for path in candidates:
        if (path / "include/cutlass/bfloat16.h").is_file():
            return path.resolve()
    raise RuntimeError(
        "no populated CUTLASS checkout found; tried " + ", ".join(map(str, candidates))
    )


_CUTLASS = _resolve_cutlass()
_PINNED_CUTLASS = "147f5673d0c1c3dcf66f78d677fd647e4a020219"
_CUTLASS_COMMIT = subprocess.check_output(
    ["git", "-C", str(_CUTLASS), "rev-parse", "HEAD"], text=True
).strip()
if _CUTLASS_COMMIT != _PINNED_CUTLASS:
    raise RuntimeError(
        f"CUTLASS at {_CUTLASS} is {_CUTLASS_COMMIT}, expected the pinned "
        f"{_PINNED_CUTLASS}"
    )

_INCLUDE_DIRS = [
    _SOURCE / "csrc",
    _SOURCE / "csrc/kerutils/include",
    _SOURCE / "csrc/sm90",
    _CUTLASS / "include",
    _CUTLASS / "tools/util/include",
    Path("/usr/local/cuda/targets/x86_64-linux/include/cccl"),
]

# Locked prefill buckets; restrictable so a single-bucket lane does not
# preallocate ~1 GiB of split accumulators it will never touch.
_ALL_BUCKETS = (1024, 2048, 4096)
_BUCKETS = tuple(
    int(tok)
    for tok in os.environ.get(
        "GLM52_FLASHMLA_PREFILL_M_BUCKETS", ",".join(str(m) for m in _ALL_BUCKETS)
    ).split(",")
    if tok.strip()
)
for _m in _BUCKETS:
    if _m not in _ALL_BUCKETS:
        raise RuntimeError(
            f"unsupported prefill bucket {_m}; expected a subset of {_ALL_BUCKETS}"
        )

_EXTENSION = load(
    name=_MODULE_NAME,
    sources=[str(path) for path in _BUILD_INPUTS],
    extra_cflags=[
        "-O3",
        "-std=c++20",
        "-DNDEBUG",
        "-Wno-deprecated-declarations",
    ],
    extra_cuda_cflags=[
        "-O3",
        "-std=c++20",
        "-DNDEBUG",
        "-D_USE_MATH_DEFINES",
        "-Wno-deprecated-declarations",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
        (
            "--ptxas-options=-v,--register-usage-level=10,"
            "--warn-on-spills,--warn-on-local-memory-usage,"
            "--warn-on-double-precision-use"
        ),
        "-lineinfo",
        "--source-in-ptx",
        "-gencode",
        "arch=compute_100f,code=sm_100f",
        "--threads",
        os.environ.get("NVCC_THREADS", "2"),
    ],
    extra_include_paths=[str(path) for path in _INCLUDE_DIRS],
    with_cuda=True,
    verbose=True,
)

_git_commit = subprocess.check_output(
    ["git", "-C", str(_SOURCE), "rev-parse", "HEAD"],
    text=True,
).strip()
_git_dirty = bool(
    subprocess.check_output(
        ["git", "-C", str(_SOURCE), "status", "--porcelain"],
        text=True,
    ).strip()
)
PROVIDER_INFO = {
    "name": (
        "glm52_flashmla_sparse_prefill_control_identity"
        if _VARIANT == "identity"
        else f"glm52_flashmla_sparse_prefill_{_VARIANT}"
    ),
    "role": "control" if _VARIANT == "identity" else "experimental",
    "selected": _VARIANT == "b3_b5_native_exact",
    "variant": _VARIANT,
    "git_commit": _git_commit + ("-dirty" if _git_dirty else ""),
    "build_id": _BUILD_ID,
    "module_name": _MODULE_NAME,
    "main_symbol_prefix": "infini_kernel_glm52_flashmla_sparse_prefill",
    "combine_source": str(_COMBINE_SOURCE),
    "cutlass_path": str(_CUTLASS),
    "cutlass_commit": _CUTLASS_COMMIT,
    "buckets": list(_BUCKETS),
    "source_sha256": {
        str(path.relative_to(_SOURCE)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in _HASH_INPUTS
    },
}

_WORKSPACES: dict[int, tuple[torch.Tensor, ...]] = {}


def initialize(*, gpu_id: int | None) -> None:
    device = torch.device("cuda" if gpu_id is None else f"cuda:{gpu_id}")
    for m in _BUCKETS:
        out = torch.empty((m, 1, 64, 512), dtype=torch.bfloat16, device=device)
        lse_base = torch.empty((m, 1, 64), dtype=torch.float32, device=device)
        lse = lse_base.transpose(1, 2)
        lse_accum = torch.empty((m + 148, 1, 64), dtype=torch.float32, device=device)
        o_accum = torch.empty(
            (m + 148, 1, 64, 512), dtype=torch.float32, device=device
        )
        _WORKSPACES[m] = (out, lse_base, lse, lse_accum, o_accum)
    _EXTENSION.reset_launch_count()


def flashmla_sparse_prefill(
    *,
    q,
    k_cache,
    cache_seqlens,
    head_dim_v,
    tile_scheduler_metadata,
    num_splits,
    softmax_scale,
    indices,
    block_table,
    is_fp8_kvcache,
):
    del cache_seqlens, block_table
    if head_dim_v != 512 or softmax_scale != 0.0625 or not is_fp8_kvcache:
        raise RuntimeError("selected provider received a non-promotional ABI")
    workspace = _WORKSPACES.get(q.shape[0])
    if workspace is None:
        raise RuntimeError("selected provider received an unsupported prefill M")
    out, lse_base, lse, lse_accum, o_accum = workspace
    _EXTENSION.launch(
        q,
        k_cache,
        indices,
        tile_scheduler_metadata,
        num_splits,
        out,
        lse_base,
        lse_accum,
        o_accum,
    )
    return out, lse


def candidate_evidence() -> dict[str, object]:
    return {
        **PROVIDER_INFO,
        "extension_file": str(Path(_EXTENSION.__file__).resolve()),
        "launch_count": int(_EXTENSION.launch_count()),
        "workspace_pointers": {
            str(m): {
                "out": int(workspace[0].data_ptr()),
                "lse_base": int(workspace[1].data_ptr()),
                "lse_view": int(workspace[2].data_ptr()),
                "lse_stride": list(workspace[2].stride()),
                "lse_accum": int(workspace[3].data_ptr()),
                "o_accum": int(workspace[4].data_ptr()),
            }
            for m, workspace in sorted(_WORKSPACES.items())
        },
    }
