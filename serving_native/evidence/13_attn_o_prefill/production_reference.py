"""Neutral candidate with the DeepGEMM state set by SGLang worker startup."""

from __future__ import annotations

import deep_gemm


# update_deep_gemm_config() applies this production default after the worker has
# selected its device.  This module is imported only inside a scheduler-wrapped
# benchmark process, before either arm is measured, so both arms see the same
# PDL-on stock implementation.
deep_gemm.set_pdl(True)


def run(inputs, runtime):
    return runtime.reference(inputs)
