from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from serving_native.candidates import allgather_grouped_broadcast
from serving_native.candidates import allgather_pynccl_native
from serving_native.candidates import allgather_torch
from serving_native import runner


class _TensorStub:
    def __init__(self, shape):
        self.shape = shape


class _CommunicatorStub:
    def __init__(self):
        self.available = True
        self.calls = []
        self.states = []

    @contextmanager
    def change_state(self, *, enable):
        self.states.append(enable)
        yield

    def all_gather(self, output, local, sizes=None):
        self.calls.append((output, local, sizes))


def _runtime(communicator, *, family="allgather", world_size=4):
    sentinel = object()
    runtime = SimpleNamespace(
        workload=SimpleNamespace(family=family),
        world_size=world_size,
        tp_group=SimpleNamespace(pynccl_comm=communicator),
        reference=lambda inputs: sentinel,
    )
    return runtime, sentinel


class AllGatherCandidateContractTest(unittest.TestCase):
    def setUp(self):
        self.local = _TensorStub((16, 6144))
        self.output = _TensorStub((64, 6144))
        self.inputs = {"local": self.local, "output": self.output}

    def test_native_pynccl_writes_the_caller_output(self):
        communicator = _CommunicatorStub()
        runtime, _ = _runtime(communicator)

        observed = allgather_pynccl_native.run(self.inputs, runtime)

        self.assertIs(observed, self.output)
        self.assertEqual(communicator.states, [True])
        self.assertEqual(communicator.calls, [(self.output, self.local, None)])

    def test_grouped_broadcast_preserves_equal_rank_chunks(self):
        communicator = _CommunicatorStub()
        runtime, _ = _runtime(communicator, world_size=4)

        observed = allgather_grouped_broadcast.run(self.inputs, runtime)

        self.assertIs(observed, self.output)
        self.assertEqual(communicator.states, [True])
        self.assertEqual(
            communicator.calls,
            [(self.output, self.local, [16, 16, 16, 16])],
        )

    def test_c10d_candidate_writes_the_caller_output(self):
        device_group = object()
        runtime = SimpleNamespace(
            workload=SimpleNamespace(
                family="allgather", execution_mode="eager_cuda_event"
            ),
            device_group=device_group,
        )
        with mock.patch.object(
            allgather_torch.torch.distributed, "all_gather_into_tensor"
        ) as collective:
            observed = allgather_torch.run(self.inputs, runtime)

        self.assertIs(observed, self.output)
        collective.assert_called_once_with(
            self.output, self.local, group=device_group
        )

    def test_c10d_candidate_fails_closed_for_graph_replay(self):
        sentinel = object()
        runtime = SimpleNamespace(
            workload=SimpleNamespace(
                family="allgather", execution_mode="cuda_graph_replay"
            ),
            device_group=object(),
            reference=lambda inputs: sentinel,
        )
        with mock.patch.object(
            allgather_torch.torch.distributed, "all_gather_into_tensor"
        ) as collective:
            observed = allgather_torch.run(self.inputs, runtime)

        self.assertIs(observed, sentinel)
        collective.assert_not_called()

    def test_missing_pynccl_fails_closed_to_reference(self):
        runtime, sentinel = _runtime(None)

        self.assertIs(allgather_pynccl_native.run(self.inputs, runtime), sentinel)
        self.assertIs(allgather_grouped_broadcast.run(self.inputs, runtime), sentinel)

    def test_unavailable_pynccl_fails_closed_to_reference(self):
        communicator = _CommunicatorStub()
        communicator.available = False
        runtime, sentinel = _runtime(communicator)

        self.assertIs(allgather_pynccl_native.run(self.inputs, runtime), sentinel)
        self.assertIs(allgather_grouped_broadcast.run(self.inputs, runtime), sentinel)
        self.assertEqual(communicator.calls, [])

    def test_wrong_family_fails_closed_to_reference(self):
        communicator = _CommunicatorStub()
        runtime, sentinel = _runtime(communicator, family="allreduce")

        self.assertIs(allgather_pynccl_native.run(self.inputs, runtime), sentinel)
        self.assertIs(allgather_grouped_broadcast.run(self.inputs, runtime), sentinel)
        self.assertEqual(communicator.calls, [])

        torch_runtime = SimpleNamespace(
            workload=SimpleNamespace(
                family="dp_sumlen_gather", execution_mode="eager_cuda_event"
            ),
            reference=lambda inputs: sentinel,
        )
        with mock.patch.object(
            allgather_torch.torch.distributed, "all_gather_into_tensor"
        ) as collective:
            self.assertIs(allgather_torch.run(self.inputs, torch_runtime), sentinel)
        collective.assert_not_called()

    def test_nearest_rank_distribution_labels(self):
        values = [float(value) for value in range(1, 11)]
        self.assertEqual(runner._nearest_rank(values, 0.1), 1.0)
        self.assertEqual(runner._nearest_rank(values, 0.9), 9.0)
        self.assertEqual(runner._nearest_rank(values, 0.95), 10.0)
        samples = [{"rank_max_ms": value} for value in values]
        self.assertEqual(runner._summary(samples)["p95_ms"], 10.0)


if __name__ == "__main__":
    unittest.main()
