# One network for any street layout

The networks of [the main page](README.md) were trained on 200 m streets and lose their lead on other lengths. These two (`checkpoints/comparisons/streets`, two training runs) were trained on random grids from 2x2 to 4x4 lights whose streets are 100 to 400 m long. They drive straight traffic with greens of at least 10 s.

The twelve test layouts are in `street-layouts.json`. "Uneven" grids have straight rows and columns with different gaps, and in "every street" grids each street has its own length. No network was trained on them. The kinds of training layouts were chosen after an earlier network showed weak spots on these twelve, so the traffic below is new to the networks, but the layouts were looked at during development.

The tables show mean delay in seconds over ten demand seeds, 300 to 309, in SUMO. The delay here counts every car: its timeLoss and its wait to enter. No car was left unfinished. The network column is the mean of the two runs. The last two columns compare the networks' mean and p95 delay with the plan.

- **Best plan** is the best fixed plan known for that single row, with its own split and offset at every light. One network drives all rows.
- **Plan and cars** is the hand-written controller of the main page, tuned again for each row. It exists for imperfect drivers only.

On average the networks' mean delay is 9% and their p95 12% below the best plans. The mean is lower in 89 of 96 comparisons (48 rows, two runs). Against the hand-written controller it is 5% lower on average, and lower in 22 of 24 rows.

## Perfect drivers

| Streets | Demand | Best plan | Networks | Mean | p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| 3x3 100 m | balanced | 18.31 | 13.53 | -26% | -10% |
| 3x3 100 m | rush | 15.36 | 14.06 | -8% | -34% |
| 3x3 150 m | balanced | 11.44 | 11.39 | -0% | +7% |
| 3x3 150 m | rush | 16.24 | 13.55 | -17% | -53% |
| 3x3 300 m | balanced | 9.27 | 8.47 | -9% | -10% |
| 3x3 300 m | rush | 7.74 | 7.53 | -3% | -7% |
| 3x3 400 m | balanced | 7.37 | 7.16 | -3% | -3% |
| 3x3 400 m | rush | 7.60 | 7.62 | +0% | -6% |
| 2x2 uneven | balanced | 9.14 | 7.32 | -20% | +2% |
| 2x2 uneven | rush | 9.41 | 8.07 | -14% | -8% |
| 3x2 every street | balanced | 11.92 | 10.34 | -13% | -6% |
| 3x2 every street | rush | 14.61 | 12.15 | -17% | -14% |
| 2x4 uneven | balanced | 10.47 | 9.43 | -10% | -12% |
| 2x4 uneven | rush | 8.42 | 8.32 | -1% | +5% |
| 3x3 every street | balanced | 11.87 | 11.79 | -1% | +6% |
| 3x3 every street | rush | 14.36 | 12.86 | -10% | -14% |
| 3x3 uneven | balanced | 10.99 | 10.36 | -6% | -12% |
| 3x3 uneven | rush | 14.20 | 12.43 | -12% | +3% |
| 4x3 every street | balanced | 15.54 | 13.98 | -10% | +4% |
| 4x3 every street | rush | 19.79 | 16.64 | -16% | -9% |
| 4x4 uneven | balanced | 16.43 | 14.97 | -9% | -9% |
| 4x4 uneven | rush | 13.51 | 15.96 | +18% | -22% |
| 4x4 every street | balanced | 15.85 | 14.12 | -11% | -2% |
| 4x4 every street | rush | 17.08 | 16.00 | -6% | +3% |

## Imperfect drivers

| Streets | Demand | Best plan | Plan and cars | Networks | Mean | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 3x3 100 m | balanced | 21.08 | 21.08 | 18.30 | -13% | +13% |
| 3x3 100 m | rush | 22.66 | 22.34 | 20.36 | -10% | -44% |
| 3x3 150 m | balanced | 14.63 | 14.63 | 14.23 | -3% | +1% |
| 3x3 150 m | rush | 24.53 | 24.17 | 21.06 | -14% | -45% |
| 3x3 300 m | balanced | 21.18 | 20.27 | 19.02 | -10% | -14% |
| 3x3 300 m | rush | 22.35 | 22.18 | 21.87 | -2% | -11% |
| 3x3 400 m | balanced | 25.33 | 23.15 | 23.50 | -7% | -8% |
| 3x3 400 m | rush | 28.66 | 27.78 | 27.58 | -4% | -14% |
| 2x2 uneven | balanced | 14.83 | 13.56 | 11.93 | -20% | -10% |
| 2x2 uneven | rush | 17.21 | 17.06 | 15.72 | -9% | -12% |
| 3x2 every street | balanced | 17.84 | 16.68 | 15.24 | -15% | -9% |
| 3x2 every street | rush | 24.02 | 22.84 | 20.86 | -13% | -19% |
| 2x4 uneven | balanced | 18.65 | 17.17 | 15.40 | -17% | -17% |
| 2x4 uneven | rush | 15.58 | 15.39 | 14.71 | -6% | -20% |
| 3x3 every street | balanced | 22.53 | 20.56 | 19.63 | -13% | -13% |
| 3x3 every street | rush | 25.56 | 24.48 | 24.42 | -4% | -27% |
| 3x3 uneven | balanced | 17.73 | 17.02 | 15.82 | -11% | -10% |
| 3x3 uneven | rush | 24.57 | 23.54 | 21.95 | -11% | -4% |
| 4x3 every street | balanced | 23.12 | 22.48 | 21.23 | -8% | -9% |
| 4x3 every street | rush | 32.18 | 31.69 | 29.49 | -8% | -11% |
| 4x4 uneven | balanced | 27.08 | 26.59 | 27.17 | +0% | -1% |
| 4x4 uneven | rush | 33.08 | 32.82 | 32.53 | -2% | -49% |
| 4x4 every street | balanced | 28.61 | 25.85 | 24.54 | -14% | -15% |
| 4x4 every street | rush | 31.65 | 30.92 | 30.76 | -3% | -1% |

## Limits

- There are only two training runs. Their mean delays differ by up to 9 percentage points in one row and by at most 3 with imperfect drivers.
- On the uneven 4x4 grid in rush with perfect drivers, the plan's mean is clearly better. The networks' p95 is lower there.
- On today's 200 m grids these networks are 1.0 to 1.3% worse than the networks trained only for them.
- With 1.4 times the traffic, networks and plans are level in the mean (seeds 100 to 109, measured during development).

## Repeat the scores

```bash
uv run python scripts/validate_streets.py --layout "3x3 every street" best_plan checkpoints/comparisons/streets/seed-0.pt
```
