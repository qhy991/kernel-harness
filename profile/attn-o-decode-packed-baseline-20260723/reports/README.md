# Raw profiler reports

Naming:

- `nsys_stock_m{16,32}` / `nsys_compiled_nk_m{16,32}`: direct packed GEMM,
  ten launches inside the profiling range.
- `nsys_layer_*_graph_m*`: first whole-graph trace; useful for graph-launch API
  evidence but intentionally has no node activities.
- `nsys_layer_*_graphnode_m*`: authoritative node-level layer replay, ten
  quant+GEMM replays.
- `full_*`: NCU full set plus PM sampling, one selected DeepGEMM launch.
- `source_*`: NCU source counters. The installed JIT kernel lacks lineinfo, so
  source locations are unresolved; the reports remain preserved.

Derived CSV/JSON/text exports are under `../analysis/`. Nsys SQLite exports are
not stored because they regenerate from the `.nsys-rep` files.
