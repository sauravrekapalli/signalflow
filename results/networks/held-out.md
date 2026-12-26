# Held-out scores of the networks

These are the scores on the five held-out demand seeds, 900000000 to 900000004, from SUMO. They were read once, after all code, networks and settings were final. The pages next to this one have the same comparisons on ten other seeds that were not used for training either, and explain each column: [200 m grids](README.md), [street layouts](street-layouts.md) and [turning traffic](turning.md).

Numbers are mean delay in seconds. The network columns are the mean over the training runs: five for the 200 m grids and for turning traffic, two for the street layouts. "std" is the spread of those runs. The "Mean" and "p95" columns compare the networks with the best plan, or with the tuned rule for turning traffic.

The first two tables use tripinfo timeLoss, as in the main README. The last two count every car and add its wait to enter. No network left a car unfinished. Numbers in parentheses are cars that other controllers left unfinished.

## Straight traffic, greens of at least 10 s

| Drivers | Demand | Best plan | Networks | std | Mean | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| perfect | 2x2 balanced | 7.67 | 6.36 | 0.09 | -17% | -6% |
| perfect | 2x2 rush | 9.34 | 7.88 | 0.02 | -16% | -4% |
| perfect | 2x2 shifting | 8.98 | 7.51 | 0.04 | -16% | -5% |
| perfect | 3x3 balanced | 7.63 | 6.75 | 0.04 | -11% | -5% |
| perfect | 3x3 rush | 10.57 | 9.40 | 0.05 | -11% | -6% |
| perfect | 3x3 shifting | 9.86 | 8.61 | 0.07 | -13% | -6% |
| imperfect | 2x2 balanced | 13.45 | 10.85 | 0.07 | -19% | -9% |
| imperfect | 2x2 rush | 16.43 | 14.47 | 0.11 | -12% | -8% |
| imperfect | 2x2 shifting | 15.53 | 13.53 | 0.06 | -13% | -9% |
| imperfect | 3x3 balanced | 15.70 | 13.27 | 0.05 | -15% | -15% |
| imperfect | 3x3 rush | 20.88 | 19.02 | 0.09 | -9% | -8% |
| imperfect | 3x3 shifting | 19.25 | 17.26 | 0.03 | -10% | -10% |

## Straight traffic, greens of at least 7 s

| Drivers | Demand | Best plan | Networks | std | Mean | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| perfect | 2x2 balanced | 7.67 | 5.60 | 0.03 | -27% | -13% |
| perfect | 2x2 rush | 7.22 | 6.24 | 0.02 | -14% | -7% |
| perfect | 2x2 shifting | 7.35 | 6.11 | 0.03 | -17% | -11% |
| perfect | 3x3 balanced | 7.46 | 6.26 | 0.04 | -16% | -8% |
| perfect | 3x3 rush | 7.66 | 6.85 | 0.04 | -11% | -4% |
| perfect | 3x3 shifting | 7.59 | 6.73 | 0.02 | -11% | -6% |
| imperfect | 2x2 balanced | 13.45 | 10.42 | 0.05 | -23% | -13% |
| imperfect | 2x2 rush | 13.62 | 12.44 | 0.05 | -9% | -10% |
| imperfect | 2x2 shifting | 13.76 | 11.86 | 0.06 | -14% | -13% |
| imperfect | 3x3 balanced | 15.70 | 13.08 | 0.05 | -17% | -17% |
| imperfect | 3x3 rush | 17.41 | 16.16 | 0.09 | -7% | -9% |
| imperfect | 3x3 shifting | 16.96 | 15.25 | 0.02 | -10% | -12% |

## Straight traffic, any street layout

| Streets | Demand | Drivers | Best plan | Networks | Mean | p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 3x3 100 m | balanced | perfect | 18.45 | 13.60 | -26% | -10% |
| 3x3 100 m | balanced | imperfect | 20.97 | 18.33 | -13% | +14% |
| 3x3 100 m | rush | perfect | 15.21 | 14.06 | -8% | -33% |
| 3x3 100 m | rush | imperfect | 22.66 | 20.04 | -12% | -45% |
| 3x3 150 m | balanced | perfect | 11.42 | 11.46 | +0% | +8% |
| 3x3 150 m | balanced | imperfect | 14.59 | 14.16 | -3% | -0% |
| 3x3 150 m | rush | perfect | 16.49 | 13.41 | -19% | -54% |
| 3x3 150 m | rush | imperfect | 24.53 | 21.00 | -14% | -46% |
| 3x3 300 m | balanced | perfect | 9.30 | 8.44 | -9% | -10% |
| 3x3 300 m | balanced | imperfect | 21.37 | 19.13 | -10% | -15% |
| 3x3 300 m | rush | perfect | 7.58 | 7.52 | -1% | -5% |
| 3x3 300 m | rush | imperfect | 22.40 | 21.79 | -3% | -11% |
| 3x3 400 m | balanced | perfect | 7.51 | 7.03 | -6% | -4% |
| 3x3 400 m | balanced | imperfect | 25.17 | 23.46 | -7% | -8% |
| 3x3 400 m | rush | perfect | 7.55 | 7.73 | +2% | -3% |
| 3x3 400 m | rush | imperfect | 28.30 | 27.29 | -4% | -13% |
| 2x2 uneven | balanced | perfect | 9.21 | 7.31 | -21% | +2% |
| 2x2 uneven | balanced | imperfect | 15.03 | 11.91 | -21% | -11% |
| 2x2 uneven | rush | perfect | 9.37 | 8.03 | -14% | -8% |
| 2x2 uneven | rush | imperfect | 16.88 | 15.28 | -10% | -12% |
| 3x2 every street | balanced | perfect | 11.91 | 10.37 | -13% | -6% |
| 3x2 every street | balanced | imperfect | 17.77 | 15.12 | -15% | -9% |
| 3x2 every street | rush | perfect | 14.44 | 12.09 | -16% | -13% |
| 3x2 every street | rush | imperfect | 23.73 | 20.73 | -13% | -17% |
| 2x4 uneven | balanced | perfect | 10.48 | 9.35 | -11% | -13% |
| 2x4 uneven | balanced | imperfect | 18.58 | 15.23 | -18% | -18% |
| 2x4 uneven | rush | perfect | 8.29 | 8.22 | -1% | +5% |
| 2x4 uneven | rush | imperfect | 15.33 | 14.61 | -5% | -19% |
| 3x3 every street | balanced | perfect | 11.86 | 11.86 | +0% | +6% |
| 3x3 every street | balanced | imperfect | 22.35 | 19.53 | -13% | -13% |
| 3x3 every street | rush | perfect | 14.34 | 12.94 | -10% | -13% |
| 3x3 every street | rush | imperfect | 25.52 | 24.29 | -5% | -26% |
| 3x3 uneven | balanced | perfect | 10.84 | 10.37 | -4% | -11% |
| 3x3 uneven | balanced | imperfect | 17.67 | 15.76 | -11% | -10% |
| 3x3 uneven | rush | perfect | 14.32 | 12.43 | -13% | +2% |
| 3x3 uneven | rush | imperfect | 24.83 | 21.73 | -12% | -5% |
| 4x3 every street | balanced | perfect | 15.53 | 14.04 | -10% | +3% |
| 4x3 every street | balanced | imperfect | 23.17 | 21.20 | -9% | -9% |
| 4x3 every street | rush | perfect | 19.85 | 16.68 | -16% | -9% |
| 4x3 every street | rush | imperfect | 31.96 | 29.35 | -8% | -11% |
| 4x4 uneven | balanced | perfect | 16.43 | 15.16 | -8% | -9% |
| 4x4 uneven | balanced | imperfect | 26.95 | 27.01 | +0% | -2% |
| 4x4 uneven | rush | perfect | 13.37 | 15.89 | +19% | -20% |
| 4x4 uneven | rush | imperfect | 32.70 | 32.28 | -1% | -50% |
| 4x4 every street | balanced | perfect | 15.76 | 14.21 | -10% | -1% |
| 4x4 every street | balanced | imperfect | 28.23 | 24.29 | -14% | -14% |
| 4x4 every street | rush | perfect | 17.09 | 15.97 | -7% | +4% |
| 4x4 every street | rush | imperfect | 31.13 | 30.48 | -2% | -0% |

## Turning traffic

| Drivers | Demand | Fixed plan | SUMO actuated | Tuned rule | Networks | Against the rule | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| perfect | 2x2 balanced | 14.2 | 16.8 | 14.6 | 10.8 | -26% | -23% |
| perfect | 2x2 rush | 42.9 | 40.3 | 29.4 | 16.1 | -45% | -38% |
| perfect | 2x2 shifting | 34.3 | 32.6 | 26.5 | 14.9 | -44% | -39% |
| perfect | 3x3 balanced | 20.1 | 25.5 | 22.0 | 15.4 | -30% | -26% |
| perfect | 3x3 rush | 66.7 | 185.7 (2653) | 42.6 | 25.6 | -40% | -38% |
| perfect | 3x3 shifting | 53.2 | 49.2 | 40.8 | 22.7 | -44% | -44% |
| imperfect | 2x2 balanced | 22.8 | 24.2 | 21.4 | 16.0 | -25% | -23% |
| imperfect | 2x2 rush | 135.1 (53) | 159.3 (270) | 78.1 | 25.4 | -68% | -63% |
| imperfect | 2x2 shifting | 74.7 (3) | 70.7 | 51.8 | 22.9 | -56% | -54% |
| imperfect | 3x3 balanced | 32.4 | 36.3 | 31.6 | 22.6 | -29% | -28% |
| imperfect | 3x3 rush | 203.3 (744) | 221.7 (962) | 139.1 (148) | 41.0 | -71% | -72% |
| imperfect | 3x3 shifting | 102.5 (41) | 106.4 (41) | 76.5 | 35.3 | -54% | -55% |

## How they were read

The networks and SUMO's actuated lights, and the plans of the first two tables, ran through `scripts/validate_grid.py --held-out` and `scripts/validate_turning.py --held-out`. The street layouts ran through the faster scorer of the training code. On one hour of all 48 cases it gives the same numbers as `scripts/validate_streets.py`. The fixed plans and the tuned rule for turning traffic run in a program that is not part of this repository.
