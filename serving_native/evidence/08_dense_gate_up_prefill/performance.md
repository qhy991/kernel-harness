# Task 08 fair performance evidence

## Contract

All final timings use one process, one scheduler-selected B200, the same
current-source stock and tensors, one nondefault stream, CUDA events around
exactly one boundary invocation, three warmup pairs, and three independent
series of ten alternating AB/BA pairs with initial orders AB, BA, AB. Builds,
JIT and output poisoning are outside timing.

Promotion requires pooled, order-balanced, AB-median and BA-median estimates
to be finite and at least `1.03x` in every series. Final execution initializes
production PDL=true once for stock and candidate. The archived PDL-false pass
is not used.

## A1 bounded current-source control

Reference is dynamic `compiled_dims=""`; candidates change only compiled
dimensions. Neither route passes every estimator in every leaf series.

| Route / series | Pooled | Balanced | AB | BA |
| --- | ---: | ---: | ---: | ---: |
| NK 1 | 1.008391 | 1.023008 | 1.025019 | 1.021000 |
| NK 2 | 1.024543 | 1.020432 | 1.034353 | 1.006699 |
| NK 3 | 1.013572 | 1.002674 | 1.053333 | 0.954451 |
| MNK 1 | 1.010615 | 1.022121 | 1.004508 | 1.040043 |
| MNK 2 | 0.995808 | 0.992007 | 1.012376 | 0.972048 |
| MNK 3 | 0.980379 | 0.985302 | 0.998579 | 0.972203 |

The generated dynamic, NK, and MNK sources/cubins are retained. There was no
global compiled registry, SM-count change, TC-target change, PDL sweep or
broad tuning.

## Final B1 and B2 gates

| Lane / series | Ref median ms | Candidate median ms | Pooled | Balanced | AB | BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 leaf 1 | 0.085792 | 0.199856 | 0.429269 | 0.428052 | 0.423832 | 0.432314 |
| B1 leaf 2 | 0.091424 | 0.201024 | 0.454791 | 0.458335 | 0.453227 | 0.463501 |
| B1 leaf 3 | 0.087024 | 0.198800 | 0.437746 | 0.439905 | 0.431932 | 0.448026 |
| B1 apply 1 | 0.133776 | 0.249536 | 0.536099 | 0.527444 | 0.500768 | 0.555541 |
| B1 apply 2 | 0.127328 | 0.246928 | 0.515648 | 0.496019 | 0.491221 | 0.500863 |
| B1 apply 3 | 0.125184 | 0.241776 | 0.517769 | 0.515109 | 0.532314 | 0.498461 |
| B2 enlarged 1 | 0.098176 | 0.130704 | 0.751132 | 0.739881 | 0.725495 | 0.754552 |
| B2 enlarged 2 | 0.095952 | 0.130080 | 0.737638 | 0.733339 | 0.721114 | 0.745771 |
| B2 enlarged 3 | 0.096064 | 0.129376 | 0.742518 | 0.749007 | 0.726515 | 0.772197 |

B2's denominator is always stock packed gate-up GEMM **plus** stock
`silu_and_mul`; it is never compared only with the GEMM for promotion.

Three stock-vs-stock identity series were run for every lane. Their
order-balanced ranges are:

- B1 leaf: 0.987301–1.014725x;
- B1 apply: 0.971162–1.042793x;
- B2 enlarged: 0.997247–1.017864x.

Each identity lane is correctly classified as a non-win. The independent
audit passes, recomputes every raw sample, confirms candidate performance
failure in all three lanes, and asserts the required predecessor veto.

## Staged stop

The plan permits containing shared-prefix, production overlap, and any graph
performance lane only after all mandatory leaf/apply/enlarged predecessor
gates survive. None survived. Production prefill is eager, so graph replay
remains a correctness/liveness proof only. No containing or overlap number is
claimed, no synthetic graph result rescues the eager failure, and NCU was not
invoked because no concrete unresolved profiler question remained.
