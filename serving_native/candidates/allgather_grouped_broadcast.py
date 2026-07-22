"""Graph-safe PyNCCL grouped-broadcast AllGather experiment.

PyNCCL implements the ``sizes=`` path as one grouped ``ncclBroadcast`` per
rank.  Equal sizes retain the same rank-ordered, caller-owned output ABI as
``ncclAllGather`` without allocating an adapter buffer.
"""

BACKEND = "pynccl_grouped_nccl_broadcast"


def run(inputs, runtime):
    if runtime.workload.family != "allgather":
        return runtime.reference(inputs)

    communicator = runtime.tp_group.pynccl_comm
    if communicator is None:
        return runtime.reference(inputs)

    local_rows = inputs["local"].shape[0]
    sizes = [local_rows] * runtime.world_size
    with communicator.change_state(enable=True):
        communicator.all_gather(
            inputs["output"],
            inputs["local"],
            sizes=sizes,
        )
    return inputs["output"]
