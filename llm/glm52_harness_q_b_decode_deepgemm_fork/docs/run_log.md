# Run log — q_b DeepGEMM fork campaign

- 2026-07-19: Cloned `sgl-project/DeepGEMM` @ `v0.1.4`, branch `glm52-experiments`.
- Built isolated overlay with Harness `.venv` python; stock `sgl-deep-gemm 0.1.4` untouched.
- Dual smoke PASS (path/version/setter isolation + numeric parity).
- Unmodified fork vs stock on q_b M16/M32: bitwise equal.
- Packed+fork candidate: harness WIN ~29% HBM.
- NCU M16 packed GEMM: DRAM ~35%, grid 148 vs 128 tiles.
- Fork commit `0b39e97`: clamp single-wave launch SMS → 128.
- Three idle gates PASS; medians M16=14.576 µs (29.26%), M32=14.768 µs (29.35%).
- Registered shared variant `glm52-qb-sm100-sms-clamp`.
