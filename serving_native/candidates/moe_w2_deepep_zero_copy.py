"""Write B300 W2 directly into DeepEP's registered next-combine buffer."""


def run(inputs, runtime):
    return runtime.run_moe_w2_deepep_ll_combine(inputs, zero_copy=True)
