"""Schema-v2 candidate for the packed attention O GEMM leaf."""

CANDIDATE_IDENTITY = "goal27 fixed-N/K DeepGEMM packed leaf"
DECLARED_FALLBACK = False


def run(inputs, runtime):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        w8a8_block_fp8_matmul_deepgemm_compiled_nk,
    )

    return w8a8_block_fp8_matmul_deepgemm_compiled_nk(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        runtime.torch.bfloat16,
    )
