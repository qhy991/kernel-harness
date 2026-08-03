"""Retired unsafe candidate kept so old commands fail explicitly."""


def run(inputs, runtime):
    raise RuntimeError(
        "moe_swiglu_valid_cta is retired: M*topk can underlaunch after EP "
        "routing; use serving_native/candidates/moe_swiglu_grid_stride.py"
    )
