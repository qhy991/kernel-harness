"""API-v1 provider for GLM-5.2 FlashMLA sparse-decode *stack* variants.

Round-2 of the ``dsa_decode_attn`` hotspot moves the **main** kernel on top of
the frozen ``P1 + combine_c2`` stack, so neither existing provider fits:
``flashmla_sparse_decode_provider.py`` pins the combine to stock and
``flashmla_combine_decode_provider.py`` pins the main to ``p1_consumer_scale``.
This one selects both independently, which is what makes the deciding
instrument possible -- the frozen stack and the candidate stack are built and
measured through the *same* provider mechanism, in one process, so the
preallocated-workspace placement term cancels instead of leaking into a
stock-relative ratio.

Both arms link ``api_combine.cpp`` and never compile the stock
``smxx/decode/combine/combine.cu`` translation unit. Distinct source sets give
distinct build ids, so no arm can silently inherit another's binary.

Compilation and fixed-buffer allocation happen before any measured callback. The
callback performs one extension call, launching the prefixed V32 main and the
prefixed combine variant on the current PyTorch CUDA stream.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


INFINI_KERNEL_API_VERSION = 1
_SOURCE = Path(
    os.environ.get(
        "GLM52_FLASHMLA_SOURCE",
        (
            "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/"
            "dsa-decode-attn/flashmla"
        ),
    )
).resolve()

# Main-kernel lineage. ``p1_consumer_scale`` is the frozen round-2 survivor and
# is the A arm (the "vs P1+c2" denominator); everything else is a round-2
# candidate identity.
_MAIN_VARIANT_SOURCES = {
    # Upstream V32 main algorithm, renamed only. Stock-identity control.
    "identity": "v32_identity.cu",
    # Frozen stack main: consumer-side scale gather (FlashMLA b5af443).
    "p1_consumer_scale": "v32_p1_consumer_scale.cu",
    # R2-A: remap logical KV buffer 0 off the Q-aliased dequant slot and narrow
    # the producers'/dequant warpgroup's bar_q_utccp wait, so the first
    # index -> gather -> dequant stage overlaps the Q TMA + UTCCP.
    "r2a_prologue_overlap": "v32_r2a_prologue_overlap.cu",
}
_COMBINE_VARIANT_SOURCES = {
    # Upstream b5af443 combine algorithm, renamed only.
    "combine_identity": "v32_combine_identity.cu",
    "combine_c1_stage8": "v32_combine_c1_stage8.cu",
    # Frozen stack combine (combine-r1 external-acceptance-candidate).
    "combine_c2_bucket_stages": "v32_combine_c2_bucket_stages.cu",
    "combine_c3_head_split": "v32_combine_c3_head_split.cu",
}

_MAIN_VARIANT = os.environ.get(
    "GLM52_FLASHMLA_MAIN_VARIANT", "p1_consumer_scale"
).strip()
_COMBINE_VARIANT = os.environ.get(
    "GLM52_FLASHMLA_COMBINE_VARIANT", "combine_c2_bucket_stages"
).strip()
if _MAIN_VARIANT not in _MAIN_VARIANT_SOURCES:
    raise RuntimeError(
        f"unsupported GLM52_FLASHMLA_MAIN_VARIANT={_MAIN_VARIANT!r}; "
        f"expected one of {sorted(_MAIN_VARIANT_SOURCES)}"
    )
if _COMBINE_VARIANT not in _COMBINE_VARIANT_SOURCES:
    raise RuntimeError(
        f"unsupported GLM52_FLASHMLA_COMBINE_VARIANT={_COMBINE_VARIANT!r}; "
        f"expected one of {sorted(_COMBINE_VARIANT_SOURCES)}"
    )

_MAIN_SOURCE = _SOURCE / "csrc/glm52_hotspot" / _MAIN_VARIANT_SOURCES[_MAIN_VARIANT]
_COMBINE_SOURCE = (
    _SOURCE / "csrc/glm52_hotspot" / _COMBINE_VARIANT_SOURCES[_COMBINE_VARIANT]
)
_CPP_SOURCE = _SOURCE / "csrc/glm52_hotspot/api_combine.cpp"
_BUILD_INPUTS = (_CPP_SOURCE, _MAIN_SOURCE, _COMBINE_SOURCE)
_HASH_INPUTS = _BUILD_INPUTS + (
    _SOURCE / "csrc/glm52_hotspot/combine.cuh",
    _SOURCE / "csrc/glm52_hotspot/combine.h",
    _SOURCE / "csrc/sm100/decode/head64/config.h",
    _SOURCE / "csrc/sm100/decode/head64/kernel.cuh",
    _SOURCE / "csrc/sm100/decode/head64/kernel.h",
    _SOURCE / "csrc/sm100/helpers.h",
    _SOURCE / "csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh",
    _SOURCE / "csrc/params.h",
)
if _COMBINE_VARIANT == "combine_c3_head_split":
    _HASH_INPUTS = _HASH_INPUTS + (
        _SOURCE / "csrc/glm52_hotspot/combine_head_split.cuh",
    )

for _path in _HASH_INPUTS:
    if not _path.is_file():
        raise RuntimeError(f"missing FlashMLA hotspot build input: {_path}")

_digest = hashlib.sha256()
for _path in _HASH_INPUTS:
    _digest.update(str(_path.relative_to(_SOURCE)).encode())
    _digest.update(_path.read_bytes())
_BUILD_ID = _digest.hexdigest()
_MODULE_NAME = (
    "infini_kernel_glm52_flashmla_sparse_decode_stack_"
    f"{_MAIN_VARIANT}__{_COMBINE_VARIANT}_" + _BUILD_ID[:16]
)
_INCLUDE_DIRS = [
    _SOURCE / "csrc",
    _SOURCE / "csrc/kerutils/include",
    _SOURCE / "csrc/sm90",
    _SOURCE / "csrc/cutlass/include",
    _SOURCE / "csrc/cutlass/tools/util/include",
    Path("/usr/local/cuda/targets/x86_64-linux/include/cccl"),
]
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
_SOURCE_SHA256 = {
    str(path.relative_to(_SOURCE)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in _HASH_INPUTS
}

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

_IS_FROZEN_STACK = (
    _MAIN_VARIANT == "p1_consumer_scale"
    and _COMBINE_VARIANT == "combine_c2_bucket_stages"
)
PROVIDER_INFO = {
    "name": (
        "glm52_flashmla_frozen_stack_p1_c2"
        if _IS_FROZEN_STACK
        else f"glm52_flashmla_stack_{_MAIN_VARIANT}__{_COMBINE_VARIANT}"
    ),
    # The frozen stack is this round's denominator, so it is a control arm --
    # never a candidate. Only a new main identity is experimental.
    "role": "control" if _IS_FROZEN_STACK else "experimental",
    "variant": f"{_MAIN_VARIANT}__{_COMBINE_VARIANT}",
    "main_variant": _MAIN_VARIANT,
    "combine_variant": _COMBINE_VARIANT,
    "git_commit": _git_commit + ("-dirty" if _git_dirty else ""),
    "build_id": _BUILD_ID,
    "module_name": _MODULE_NAME,
    "source_module_name": _MODULE_NAME,
    "main_symbol_prefix": "infini_kernel_glm52_flashmla_sparse_decode",
    "combine_symbol_prefix": (
        "infini_kernel_glm52_flashmla_sparse_decode_combine"
    ),
    "stock_combine_translation_unit_linked": False,
    "prebuilt_so": None,
    "source_sha256": _SOURCE_SHA256,
}

# Workspaces are shared across every arm in the process, on purpose.
#
# SGLang derives the provider module name from the provider *path*, so switching
# arms re-imports this file and would otherwise allocate a fresh set of
# workspaces per activation.  That is not merely wasteful -- the hotspot
# providers preallocate their reduction workspaces while installed stock draws
# them from the caching allocator, and these kernels are sensitive to buffer
# placement, so giving each arm its own o_accum leaks a placement term into a
# paired A/B ratio that the same-binary null cannot see (both null arms would
# share one allocation).  Holding one set in a process-global module keyed by
# device makes every arm launch into byte-identical addresses, so the paired
# comparison is strictly about the kernels' machine code.
_WORKSPACE_HOLDER = "_glm52_flashmla_stack_shared_workspaces"


def _shared_workspaces() -> dict[tuple[int, int], tuple[torch.Tensor, ...]]:
    import sys as _sys
    import types as _types

    holder = _sys.modules.get(_WORKSPACE_HOLDER)
    if holder is None:
        holder = _types.ModuleType(_WORKSPACE_HOLDER)
        holder.workspaces = {}
        _sys.modules[_WORKSPACE_HOLDER] = holder
    return holder.workspaces


_WORKSPACES: dict[int, tuple[torch.Tensor, ...]] = {}


def initialize(*, gpu_id: int | None) -> None:
    device = torch.device("cuda" if gpu_id is None else f"cuda:{gpu_id}")
    shared = _shared_workspaces()
    for m in (16, 32):
        key = (device.index or 0, m)
        if key not in shared:
            out = torch.empty(
                (m, 1, 64, 512), dtype=torch.bfloat16, device=device
            )
            lse_base = torch.empty(
                (m, 1, 64), dtype=torch.float32, device=device
            )
            lse = lse_base.transpose(1, 2)
            lse_accum = torch.empty(
                (m + 148, 1, 64), dtype=torch.float32, device=device
            )
            o_accum = torch.empty(
                (m + 148, 1, 64, 512), dtype=torch.float32, device=device
            )
            shared[key] = (out, lse_base, lse, lse_accum, o_accum)
        _WORKSPACES[m] = shared[key]
    _EXTENSION.reset_launch_count()


def flashmla_sparse_decode(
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
        raise RuntimeError("selected provider received an unsupported M")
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
