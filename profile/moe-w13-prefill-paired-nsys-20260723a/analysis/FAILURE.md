# Collection attempt 20260723a

This immutable attempt stopped after the paired Nsys capture and SQLite export.
Nsight Systems 2025.6.3 rejected `nsys stats` on the `.nsys-rep` because the
explicitly exported sibling SQLite file already existed and was newer than the
report. Consequently `cuda_gpu_trace.csv` is empty and no NCU collection was
started.

The completed `.nsys-rep`, SQLite export, line-info JIT cache, harness JSON, and
compiler/symbol manifests are retained as failure evidence. They are not used
for the final profiler comparison. The corrected `20260723b` collection passes
the already-exported SQLite file directly to `nsys stats`, as supported by its
CLI contract, and uses entirely new run directories.
