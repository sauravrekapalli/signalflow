# One network for turning traffic

In these runs every car turns left with probability 0.1 and right with probability 0.1 at each light. There is one lane per road, so a car that waits for a gap to turn left holds up everyone behind it. Controllers made for straight traffic jam in rush.

`checkpoints/comparisons/turning` has five training runs of one network. It reads the position, speed and next turn of every car near a light, and picks one of six greens every second: both roads of an axis, or one road alone. Greens last 10 to 60 s and yellow 4 s, as in the rest of the project. [DESIGN.md](../../DESIGN.md) explains the inputs.

The tables show mean delay in seconds in SUMO over ten demand seeds, 300 to 309, which no training, tuning or choice used. The delay counts every car, finished or not: its timeLoss and its wait to enter. A number in parentheses is the cars left unfinished at the end of the hour, over all ten hours. The network column is the mean of the five runs, which left no car unfinished.

- **Fixed plan** and **tuned rule** are tuned for each single row. The rule is max-pressure control that sees every car, picks among the same six greens and has seven tuned weights. It is the strongest opponent. Both run in a separate program that is not part of this repository.
- **SUMO actuated** is SUMO's own actuated program with the two usual greens and the same limits.

## Perfect drivers

| Demand | Fixed plan | SUMO actuated | Tuned rule | Networks | Against the rule | p95, rule | p95, networks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x2 balanced | 14.8 | 17.1 | 15.0 | 10.9 | -27% | 37 | 28 |
| 2x2 rush | 50.4 | 47.3 | 31.5 | 16.4 | -48% | 78 | 46 |
| 2x2 shifting | 39.4 | 37.1 | 27.6 | 15.0 | -45% | 72 | 41 |
| 3x3 balanced | 19.7 | 25.2 | 21.3 | 15.4 | -28% | 49 | 37 |
| 3x3 rush | 73.0 | 62.8 | 44.8 | 25.4 | -43% | 105 | 60 |
| 3x3 shifting | 51.8 | 49.5 | 40.4 | 22.6 | -44% | 95 | 55 |

## Imperfect drivers

| Demand | Fixed plan | SUMO actuated | Tuned rule | Networks | Against the rule | p95, rule | p95, networks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2x2 balanced | 23.4 | 24.4 | 21.5 | 16.1 | -25% | 48 | 37 |
| 2x2 rush | 155.4 (364) | 182.6 (628) | 92.8 (3) | 26.3 | -72% | 204 | 67 |
| 2x2 shifting | 79.7 (9) | 79.9 (1) | 56.4 | 23.6 | -58% | 142 | 61 |
| 3x3 balanced | 32.3 | 35.3 | 31.3 (1) | 22.4 | -28% | 66 | 48 |
| 3x3 rush | 193.5 (1142) | 221.7 (2624) | 139.5 (232) | 41.0 | -71% | 321 | 90 |
| 3x3 shifting | 99.7 (23) | 104.4 (92) | 79.7 (1) | 35.5 | -55% | 190 | 81 |

## Other findings

These come from ten or four other demand seeds that were also used during development.

- On twelve other street layouts, from 2x2 to 4x4 lights with streets of 100 to 400 m and imperfect drivers, the same networks have a mean delay of 32.7 s (geometric mean over 24 cases). The tuned rule has 67.7 s, fixed plans 85.0 s and actuated lights 100.7 s.
- With only the two usual greens a network gets 28.9 s instead of 20.8 s over the twelve cases above, and without knowing the next turns 24.5 s. Each of these is one training run.
- On straight traffic these networks are about 4% worse than the networks trained only for it.

## Limits

- The network knows the next turn of every car up to 400 m away. A real light would need cameras or connected cars for that, and would learn of a turn only from the blinker or the lane.
- A light may go from one road alone to both roads without a yellow for the left turn. Real signals show a yellow arrow there.
- All scores are simulated, with one lane per road and no pedestrians.

## Repeat the scores

```bash
uv run python scripts/validate_turning.py checkpoints/comparisons/turning/seed-0.pt actuated --scenario grid_3x3-rush_ew --seeds 300 301 302 303 304 305 306 307 308 309
```
