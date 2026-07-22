# Profiler artifacts

This directory is intentionally empty at campaign creation. The locked TP4 profile
script records Nsight Systems reports, exported statistics, NCCL logs, topology, and
B200 `gb10x` GPU-metric samples, including NVLink request/response utilization.
Those counters are percentages, not exact bytes; derive payload bytes from the traced
NCCL count and datatype. Nsight Compute is required only if a proposed change adds or
modifies device code; record its exact kernel filter and report here.

Profiler timing is not benchmark evidence: NCCL TRACE, CUDA graph node tracing,
event tracing, and 10 kHz GPU metrics all perturb latency. The report is used for
kernel identity, algorithm/protocol, launch/event gaps, and overlap only.

TP4 traces remain diagnostic and cannot establish TP8 algorithm, protocol, traffic,
or latency behavior.
