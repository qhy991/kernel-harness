"""Fork-probe candidate: calls the ISOLATED task-local FlashMLA fork build.

Loads flash_mla from fork/src/FlashMLA (built --inplace, so flash_mla/*.so lives
there). Never touches the Harness .venv. Used to (a) reproduce stock latency from a
source build (Codex's contamination gate) and (b) measure kernel variants.

Contract: run(inputs) -> (output, max_logits, lse), matching the stock reference.
Stateless: reads inputs verbatim, no re-seed / re-quant / mutation.
"""
from __future__ import annotations
import glob, os, sys

_FORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fork", "src", "FlashMLA")
_FORK = os.path.abspath(_FORK)

# Fail LOUDLY rather than silently benchmark the wrong binary. The isolated fork must
# actually exist and be built; a stale/installed `flash_mla` must not shadow it.
if not os.path.isdir(_FORK):
    raise RuntimeError(
        f"task-local FlashMLA fork not found at {_FORK}. "
        "Rebuild per fork/REPRODUCE.md before using fork_candidate.")
if not glob.glob(os.path.join(_FORK, "flash_mla", "cuda*.so")):
    raise RuntimeError(
        f"FlashMLA fork extension not built under {_FORK}/flash_mla (no cuda*.so). "
        "Rebuild per fork/REPRODUCE.md.")

# Put the fork first on sys.path, and evict any already-imported non-local `flash_mla`
# (sys.modules takes precedence over sys.path, so a pre-imported package would win).
if sys.path[:1] != [_FORK]:
    sys.path.insert(0, _FORK)
for _m in [m for m in sys.modules if m == "flash_mla" or m.startswith("flash_mla.")]:
    _f = getattr(sys.modules[_m], "__file__", "") or ""
    if not os.path.abspath(_f).startswith(_FORK + os.sep):
        del sys.modules[_m]

# Isolated fork: flash_mla.flash_mla_sparse_fwd from the task-local build, NOT
# sgl_kernel.flash_mla. Assert it actually resolved under _FORK before trusting it.
import flash_mla as _fm  # noqa: E402
_fm_file = os.path.abspath(getattr(_fm, "__file__", "") or "")
if not _fm_file.startswith(_FORK + os.sep):
    raise RuntimeError(
        f"`flash_mla` resolved to {_fm_file or '<unknown>'}, not the task-local fork "
        f"under {_FORK}. A non-local flash_mla is shadowing the fork.")
_fork_sparse_fwd = _fm.flash_mla_sparse_fwd  # from the validated task-local module


def run(inputs: dict):
    return _fork_sparse_fwd(inputs["q"], inputs["kv"], inputs["indices"],
                            inputs["sm_scale"], inputs["d_v"])
