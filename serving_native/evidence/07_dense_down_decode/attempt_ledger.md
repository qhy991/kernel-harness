# Task 07 bounded attempt ledger

All timings below are copied from persisted schema-v2 result JSON. No
historical or probe timing is promoted.

## A1 — per-call DeepGEMM fixed N/K

The candidate changes only `compiled_dims=""` to `compiled_dims="nk"` in the
same installed stock package.

| M | Mode | Aggregate pooled | Aggregate order-balanced | AB median | BA median | Gate |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 16 | eager | 0.9856 | 0.9898 | 0.9922 | 0.9874 | reject |
| 16 | graph | 1.1505 | 1.1849 | 1.1740 | 1.1959 | graph-only |
| 32 | eager | 0.9964 | 1.0000 | 0.9972 | 1.0028 | reject |
| 32 | graph | 1.1647 | 1.1556 | 1.1615 | 1.1497 | graph-only |

Every A1 eager series failed the 1.03 estimator floor. Exact-M `mnk` was not
attempted because the plan permits it only when the NK result or generated
code justifies expansion. A graph-only gain cannot rescue eager failure.

## B1 — bounded one-SM swap-AB feasibility

The required CUTLASS 4.2.1 portfolio was compiled and run with production
packed scales:

| M | Logical tile | Cluster | Correctness | Decision |
| ---: | --- | --- | --- | --- |
| 16 | 128x16x128 | 1x1x1 | bitwise exact | advance |
| 16 | 256x16x128 | 1x1x1 | fresh cubin illegal address | reject |
| 32 | 128x32x128 | 1x1x1 | bitwise exact | advance |
| 32 | 256x32x128 | 1x1x1 | fresh cubin illegal address | reject |

The first 256-row build produced an exact first M128 subtile and a
deterministically rotated second subtile. Controlled repeated-weight and
uniform-scale inputs showed a one-column cyclic permutation in the second
physical M128 region, ruling out a scale-magnitude error. Descriptor-offset,
fresh-subdescriptor, and split-TMA/swizzle-origin correctness diagnostics did
not yield a valid tile; the final fresh-cubin split-TMA form faults and is
retained as a rejected attempt. These were correctness diagnostics, not NCU
or performance-driven refinements. No NCU run and no profile-justified
schedule refinement was performed.

The valid 128-row cubins are bitwise exact for both M values. Untimed CUPTI
leaf samples show the device kernel opportunity:

| M | Stock kernel | B1 kernel | Device-only speedup |
| ---: | ---: | ---: | ---: |
| 16 | 8.192 µs | 4.832 µs | 1.6954 |
| 32 | 8.704 µs | 5.056 µs | 1.7215 |

Those device-only samples are diagnostic, not promotional estimators.

## B1 fair end-to-end boundary results

All rows use three independent same-process AB/BA series with 50 pairs per
series. The JSON gate additionally requires pooled, order-balanced, AB
median, and BA median to be finite and at least 1.03 in every series.

Every CUDA-Graph lane passed. Every eager lane failed:

| Boundary | M | Eager order-balanced | Graph order-balanced |
| --- | ---: | ---: | ---: |
| packed leaf | 16 | 0.9841 | 1.2343 |
| BF16 apply | 16 | 0.9916 | 1.2061 |
| shared down_proj | 16 | 0.9844 | 1.1952 |
| full shared block | 16 | 0.9442 | 1.0688 |
| reached overlap/merge | 16 | 0.9556 | 1.0744 |
| packed leaf | 32 | 0.9721 | 1.2412 |
| BF16 apply | 32 | 0.9882 | 1.2155 |
| shared down_proj | 32 | 1.0043 | 1.2161 |
| full shared block | 32 | 0.9737 | 1.0685 |
| reached overlap/merge | 32 | 0.9484 | 1.0706 |

The candidate is therefore a real faster cubin and a graph-only boundary
winner, but not a production replacement. The required eager gate fails
independently for M16 and M32.

## Stock identity controls and host-wrapper policy

All twenty stock-vs-stock callable identity controls were run with the same
three-series/50-pair contract. Graph controls remain near parity; eager
controls expose the ordinary callable-arm overhead (aggregate
order-balanced range 0.9564–0.9931).

The candidate measurements are not divided by or otherwise “corrected” using
identity controls. The user explicitly forbids a faster host wrapper, and the
promotion contract measures the whole existing Python boundary. The raw
one-SM device gain therefore remains diagnostic when the unmodified callable
boundary fails.

## Terminal consequence

At least one required local eager performance gate fails for both independent
M buckets. The exact terminal disposition is `no-replacement`; production
remains stock/default-off. External checkpoint acceptance is not reached and
cannot overturn the local failure.
