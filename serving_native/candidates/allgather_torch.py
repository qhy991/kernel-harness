"""Example candidate that compares raw NCCL against SGLang's group wrapper."""

import torch


BACKEND = "torch.distributed NCCL"


def run(inputs, runtime):
    if runtime.workload.family != "allgather":
        return runtime.reference(inputs)

    torch.distributed.all_gather_into_tensor(
        inputs["output"], inputs["local"], group=runtime.device_group
    )
    return inputs["output"]
