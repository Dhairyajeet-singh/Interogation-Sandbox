# Stage 12 results

## E1 — what the cache saves

| suspects | forked | naive | saved | % |
|---|---|---|---|---|
| 2 | 259 | 395 | 136 | 34% |
| 3 | 324 | 596 | 272 | 46% |
| 4 | 391 | 799 | 408 | 51% |
| 5 | 454 | 998 | 544 | 54% |
| 6 | 514 | 1194 | 680 | 57% |
| 7 | 575 | 1391 | 816 | 59% |
| 8 | 639 | 1591 | 952 | 60% |

## E2 — does branching help

| policy | recall | solve rate | runs |
|---|---|---|---|
| argmax | 0.25 | 0.40 | 30 |
| random | 0.09 | 0.43 | 30 |
| single | 0.17 | 0.30 | 30 |

argmax beats random (0.25 vs 0.09). The scoring function carries information.

## E3 — memory budget

| budget MB | hit rate | gpu | int8 | cpu | recomputes |
|---|---|---|---|---|---|
| 512 | 100% | 4.4 | 0.0 | 0.0 | 0.0 |
| 128 | 100% | 4.4 | 0.0 | 0.0 | 0.0 |
| 64 | 100% | 1.6 | 0.6 | 2.2 | 0.0 |
| 32 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |
| 16 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |
| 8 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |
| 4 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |
| 2 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |
| 1 | 100% | 0.0 | 0.0 | 4.4 | 0.0 |

## E4 — scoring weights

| coverage | verifiable | contradiction | recall |
|---|---|---|---|
| 0.00 | 0.00 | 1.00 | 0.33 |
| 1.00 | 0.00 | 0.00 | 0.20 |
| 0.00 | 1.00 | 0.00 | 0.20 |
| 0.45 | 0.25 | 0.30 | 0.20 |
| 0.34 | 0.33 | 0.33 | 0.20 |
| 0.20 | 0.20 | 0.60 | 0.20 |
| 0.60 | 0.20 | 0.20 | 0.20 |

Best: {'contradiction': 1.0, 'coverage': 0.0, 'verifiable': 0.0}. These are the defaults, and this table is why — not an argument.