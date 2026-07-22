"""Compare raw torch/NCCL while preserving an out-of-place AllReduce ABI.

The clone is deliberately inside ``run``: it is the adapter cost a raw in-place
collective must pay when the production reference returns a distinct tensor.
"""

import torch


def run(inputs, runtime):
    output = inputs["local"].clone()
    torch.distributed.all_reduce(output, group=runtime.device_group)
    return output
