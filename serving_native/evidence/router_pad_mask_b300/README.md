# B300 router padded-ID mask evidence

The source artifacts live at
`B300-M2:/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/router_pad_mask_nsys_micro_20260802ap`.
Only the small reports are copied here; `SHA256SUMS` pins the nsys report and
SQLite as well.

The default-off SGLang implementation is commit `7264a8f4a`
(`opt(glm52): fuse router padded-ID mask`).

The trace contains separate captured graphs for the exact stock two-kernel
boundary and the fused one-kernel candidate. Graph-only p50 is 3.664 us stock
versus 2.816 us fused, a 1.301x boundary speedup and 0.848 us saved per layer.
The 18 graph replays per arm are interleaved, including alternating S/F and F/S
measured pairs. Per-pair boundary speedup is 1.165x minimum, 1.193x p10 and
1.302x median, so the device-side win does not depend on measuring one arm first.
This is device-side evidence only; the 8xB300 fixed-KV serving gate remains
required. `harness-probe-M16-20260802.json` is correctness evidence and is
explicitly probe-only (`repeat=1`, restricted sweep), not a performance verdict.
