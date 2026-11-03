# What P5 can and cannot detect (power_v1)

Paired lift = precision of the selected UP calls minus the date-matched realised UP rate, in percentage points. 'Smallest detectable' is the lift found in at least 80% of replicates at two-sided alpha 0.05, under the conditional null. Primary label, non-overlapping decisions.

| Horizon | N | Coverage | Calls | Smallest detectable lift (pp) | Effective independent obs |
|---|---|---|---|---|---|
| 14 d | 100 | 5% | 1059 | 2.5 | 56 |
| 14 d | 100 | 10% | 1447 | 2.0 | 62 |
| 14 d | 100 | 20% | 1999 | 1.4 | 80 |
| 14 d | 50 | 5% | 573 | 3.5 | 40 |
| 14 d | 50 | 10% | 736 | 2.7 | 55 |
| 14 d | 50 | 20% | 1007 | 2.2 | 71 |
| 28 d | 100 | 5% | 528 | 3.8 | 113 |
| 28 d | 100 | 10% | 796 | 2.8 | 117 |
| 28 d | 100 | 20% | 1180 | 2.2 | 104 |
| 28 d | 50 | 5% | 284 | 5.3 | 63 |
| 28 d | 50 | 10% | 404 | 4.0 | 64 |
| 28 d | 50 | 20% | 598 | 3.0 | 105 |
| 7 d | 100 | 5% | 1867 | 1.9 | 132 |
| 7 d | 100 | 10% | 2503 | 1.3 | 142 |
| 7 d | 100 | 20% | 3544 | 1.2 | 145 |
| 7 d | 50 | 5% | 1011 | 2.5 | 155 |
| 7 d | 50 | 10% | 1286 | 2.2 | 157 |
| 7 d | 50 | 20% | 1809 | 1.5 | 183 |

A lift smaller than the figure for its row is `INSUFFICIENT_EVIDENCE`, not 'the model failed'. A lift of the stated size or larger would be detected about four times in five.
