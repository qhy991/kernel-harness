"""Example candidate that compares raw NCCL against SGLang's group wrapper."""

import torch


BACKEND = "torch.distributed NCCL"
SUPPORTED_FAMILIES = ("allgather",)


def is_applicable(inputs, runtime):
    return (
        runtime.workload.family in SUPPORTED_FAMILIES
        and runtime.workload.execution_mode != "cuda_graph_replay"
        and getattr(runtime, "device_group", None) is not None
    )


def run(inputs, runtime):
    if not is_applicable(inputs, runtime):
        return runtime.reference(inputs)

    torch.distributed.all_gather_into_tensor(
        inputs["output"], inputs["local"], group=runtime.device_group
    )
    return inputs["output"]
