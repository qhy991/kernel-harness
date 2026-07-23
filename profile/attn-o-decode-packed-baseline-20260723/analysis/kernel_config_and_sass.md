# DeepGEMM configuration and executable audit

## Selected configurations

Both buckets launch one complete SM wave:

| Variant | Compile-time M/N/K | Grid | Block | Dynamic shared memory | Registers/thread |
|---|---|---:|---:|---:|---:|
| stock | `0 / 0 / 0` | 148 | 256 | 231,212 B | 37 |
| `compiled_nk` | `0 / 6144 / 16384` | 148 | 256 | 231,212 B | 36 |

The remaining template parameters are identical: 128x128x128 main tile,
runtime-M tile 16, 12 stages, two-CTA cluster mode, and 148 SMs. Exact generated
instantiations and cubins are preserved in `../configs/`.

The selected source SHA-256 values are:

- stock: `403cbf21bbeec1a29208f5b1b6b535d54d960a297f320fab546ccba66058ef32`
- compiled N/K:
  `48eebfc4081796608f793afe77d598b6679cc4ee1e0ee5efcf00acb74b7dfca7`

The M16 and M32 JIT cubins have different container hashes, but `nvdisasm`
produces byte-identical decoded SASS within each variant:

- stock SASS:
  `1f48a51b9fdae33970bb15df4b74df46e8a7b502d2f3f1dde478e82dc056a7b6`
- compiled-N/K SASS:
  `be4d3f79d51b04e88f5250d047ac1d7f94a7c3fd5903f484e39c810ff3b9fe34`

Thus M remains runtime-dynamic, while fixed N/K produce one reusable executable
for both decode buckets.

## Static executable delta

| Measure | Stock | Compiled N/K | Delta |
|---|---:|---:|---:|
| decoded SASS instructions | 2,200 | 1,072 | -51.3% |
| `UMOV` records | 400 | 98 | -75.5% |
| branch records | 143 | 92 | -35.7% |
| `UTCQMMA.2CTA` static records | 90 | 16 | generalized paths removed |
| registers/thread | 37 | 36 | -1 |
| stack/local memory | 0/0 | 0/0 | unchanged |

The smaller executable is not a different GEMM algorithm. It specializes the
general DeepGEMM SM100 template so the compiler removes unused dimension and
tail paths. Full disassembly, instruction mixes, and `cuobjdump` resource
reports are under `sass/`.

## Dynamic NCU delta

| Bucket | Executed instructions/SM, stock -> candidate | Active cycles/SM subpartition | DRAM read |
|---|---:|---:|---:|
| M16 | 1,439.99 -> 1,221.09 (-15.20%) | 19,059.75 -> 15,268.42 (-19.89%) | 101.757 -> 101.736 MB |
| M32 | 2,633.47 -> 2,219.47 (-15.72%) | 34,380.94 -> 29,411.97 (-14.45%) | 102.019 -> 102.018 MB |

There are no measured local loads/stores or spills. The candidate moves the same
weight-dominated byte volume and wins by removing generalized instruction and
control overhead, which lets the same memory stream complete faster.

Source-level NCU attribution is unavailable because the installed DeepGEMM JIT
cubin lacks line information; all `SourceCounters` samples map to `?:0`. The
raw source reports are retained, and the exact generated template plus decoded
SASS provide the executable attribution instead.
