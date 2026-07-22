# Profiler artifacts

This directory is intentionally empty at campaign creation. The locked TP4 profile
script records Nsight Systems reports, exported statistics, NCCL logs, topology, and
B200 `gb10x` GPU-metric samples, including NVLink request/response utilization.
Those counters are percentages, not exact bytes; logical payload bytes follow from
the traced NCCL count and datatype, but must not be labeled physical NVLink wire
traffic. Nsight Compute is required only if a proposed change adds or
modifies device code; record its exact kernel filter and report here.

After `nsys export --type=sqlite`, extract the relevant graph, collective, NVTX,
and metric-table inventory with:

```bash
profile/dp-allgather-production-b200-20260722/analysis/nsys_collective_report.py \
  <report.sqlite> --output <collective-report.json>
```

Profiler timing is not benchmark evidence: NCCL TRACE, CUDA graph node tracing,
event tracing, and 10 kHz GPU metrics all perturb latency. The report is used for
kernel identity, algorithm/protocol, launch/event gaps, and overlap only.
`--warmup` and `--repeat` may reduce the profiled sampling loop when scheduler gaps
are short; this never changes the 5-warmup/30-repeat benchmark eligibility gate.

Use `--nccl-algo` and `--nccl-proto` on the profiler helper to reproduce one
forced configuration from the diagnostic lane. The exact values are persisted in
`profile.env`; `auto` first unsets both variables. Failed/intruded profiler bundles
carry `INCOMPLETE.txt` and are not trace evidence.

TP4 traces remain diagnostic and cannot establish TP8 algorithm, protocol, traffic,
or latency behavior.
