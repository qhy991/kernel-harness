"""Fork-probe candidate: calls the ISOLATED task-local FlashMLA fork build.

Loads flash_mla from fork/src/FlashMLA (built --inplace, so flash_mla/*.so lives
there). Never touches the Harness .venv. Used to (a) reproduce stock latency from a
source build (Codex's contamination gate) and (b) measure kernel variants.

Contract: run(inputs) -> (output, max_logits, lse), matching the stock reference.
Stateless: reads inputs verbatim, no re-seed / re-quant / mutation.
"""
from __future__ import annotations
import os, sys

_FORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fork", "src", "FlashMLA")
_FORK = os.path.abspath(_FORK)
if _FORK not in sys.path:
    sys.path.insert(0, _FORK)

# Isolated fork: this is flash_mla.flash_mla_sparse_fwd from the task-local build,
# NOT sgl_kernel.flash_mla. The .so is flash_mla/cuda*.so inside the fork tree.
from flash_mla import flash_mla_sparse_fwd as _fork_sparse_fwd  # noqa: E402


def run(inputs: dict):
    return _fork_sparse_fwd(inputs["q"], inputs["kv"], inputs["indices"],
                            inputs["sm_scale"], inputs["d_v"])
