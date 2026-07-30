# Final named-question NCU capture

Target: the exact B4 `persistent_clc_refine_128x64` cubin and its same-session
stock leaf reference. Nsight Compute replay duration is diagnostic and cannot
override the completed paired-latency veto.

Questions:

1. Does the candidate actually execute the modeled 96-CTA single wave at one
   active CTA per SM, and what achieved occupancy follows from its 76-register,
   214,016-byte dynamic-shared-memory launch?
2. After removing B2's 12-CTA tail wave, is the candidate limited by scheduler
   issue/eligible-warp behavior, tensor-pipe utilization, or memory throughput?
3. Against the exact stock kernel captured on the same physical B200, do the
   SpeedOfLight and MemoryWorkloadAnalysis sections reveal any remaining
   device-code mechanism capable of recovering the failed 1.03x leaf and
   complete-region gates?

The capture is intentionally limited to `LaunchStats`, `Occupancy`,
`SpeedOfLight`, `SchedulerStats`, and `MemoryWorkloadAnalysis`.
