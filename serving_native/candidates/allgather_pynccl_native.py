"""Direct PyNCCL control for the caller-owned row-gather ABI.

This is intentionally equivalent to the GroupCoordinator graph-mode branch.
It proves that candidate dispatch itself does not add allocation or copies.
"""

BACKEND = "pynccl_nccl_allgather"


def run(inputs, runtime):
    if runtime.workload.family != "allgather":
        return runtime.reference(inputs)

    communicator = runtime.tp_group.pynccl_comm
    if communicator is None:
        return runtime.reference(inputs)

    with communicator.change_state(enable=True):
        communicator.all_gather(inputs["output"], inputs["local"])
    return inputs["output"]
