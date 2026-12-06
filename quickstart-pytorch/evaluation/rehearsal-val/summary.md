# Frozen-model evaluation summary (val)

Percentage-point differences are calculated from unrounded metric values.

## Label flipping — organamnist

| Seed | FedAvg targeted-error increase (pp) | Median increase (pp) | FedAvg − median (pp) |
|---:|---:|---:|---:|
| 42 | 11.80 | 4.93 | 6.87 |
| 43 | 37.32 | 10.92 | 26.41 |
| 44 | 14.96 | 4.93 | 10.04 |
| 45 | 32.39 | 5.11 | 27.29 |
| 46 | 19.37 | 9.33 | 10.04 |
| 47 | 26.76 | 5.46 | 21.30 |
| 48 | 14.26 | 4.93 | 9.33 |
| 49 | 28.35 | 5.63 | 22.71 |
| 50 | 21.83 | 10.92 | 10.92 |
| 51 | 48.42 | 15.14 | 33.27 |
| **Mean** |  |  | **17.82** |

## Label flipping — organcmnist

| Seed | FedAvg targeted-error increase (pp) | Median increase (pp) | FedAvg − median (pp) |
|---:|---:|---:|---:|
| 42 | 25.00 | 14.39 | 10.61 |
| 43 | 27.27 | 16.67 | 10.61 |
| 44 | 25.76 | 14.39 | 11.36 |
| 45 | 18.18 | 12.12 | 6.06 |
| 46 | 10.61 | 6.06 | 4.55 |
| 47 | 21.21 | 12.12 | 9.09 |
| 48 | 12.88 | 9.09 | 3.79 |
| 49 | 27.27 | 13.64 | 13.64 |
| 50 | 31.82 | 17.42 | 14.39 |
| 51 | 23.48 | 8.33 | 15.15 |
| **Mean** |  |  | **9.92** |

## Label flipping — organsmnist

| Seed | FedAvg targeted-error increase (pp) | Median increase (pp) | FedAvg − median (pp) |
|---:|---:|---:|---:|
| 42 | 32.14 | 17.14 | 15.00 |
| 43 | 37.14 | 25.71 | 11.43 |
| 44 | 37.86 | 39.29 | -1.43 |
| 45 | 20.71 | 17.14 | 3.57 |
| 46 | 25.71 | 12.86 | 12.86 |
| 47 | 12.14 | 7.86 | 4.29 |
| 48 | 27.86 | 16.43 | 11.43 |
| 49 | 22.14 | 17.86 | 4.29 |
| 50 | 35.71 | 22.14 | 13.57 |
| 51 | 24.29 | 20.00 | 4.29 |
| **Mean** |  |  | **7.93** |

## Overlay — organamnist

| Seed | FedAvg accuracy change (pp) | Median change (pp) | Median − FedAvg (pp) |
|---:|---:|---:|---:|
| 42 | -0.23 | 0.46 | 0.69 |
| 43 | -2.88 | -2.42 | 0.46 |
| 44 | -13.31 | -2.23 | 11.08 |
| 45 | -1.85 | 3.30 | 5.15 |
| 46 | 0.68 | -5.76 | -6.44 |
| **Mean** |  |  | **2.19** |

## Frozen validation benchmark check

| Comparison | Expected (pp) | Recomputed (pp) |
|---|---:|---:|
| label-flipping · organamnist | 17.82 | 17.82 |
| label-flipping · organcmnist | 9.92 | 9.92 |
| label-flipping · organsmnist | 7.93 | 7.93 |
| overlay · organamnist | 2.19 | 2.19 |

All four validation benchmarks reproduced within 0.0051 pp.
