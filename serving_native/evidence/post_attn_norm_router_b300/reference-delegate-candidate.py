"""Identity-timing control for post_attn_norm_router_b300_decode.

This is evidence, not an optimized candidate: it deliberately traverses the same
glm52_ops.reference dispatch as the evaluator's reference arm. A direct spelling of
the same four production kernels was measured separately to expose wrapper/session
timing bias.
"""
import importlib.util
from pathlib import Path


_OPS_PATH = Path(__file__).resolve().parents[3] / "testbench/harness/glm52_ops.py"
_SPEC = importlib.util.spec_from_file_location("identity_glm52_ops", _OPS_PATH)
glm52_ops = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(glm52_ops)


def run(inputs: dict):
    return glm52_ops.reference(
        "post_attn_norm_router_b300", "decode", inputs
    )
