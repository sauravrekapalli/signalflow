# Networks that see where the cars are

One network per training run drives every light of both grids, in balanced, rush and shifting demand, with perfect and with imperfect drivers. There are five training runs for greens of at least 10 s (`checkpoints/comparisons/green10`) and five for greens of at least 7 s (`green7`).

The tables show mean tripinfo timeLoss in seconds over ten demand seeds, 300 to 309. No training, tuning or choice used these seeds. They come from SUMO, and no vehicle was left unfinished. The network column is the mean of the five runs.

The same comparison on the held-out seeds is in [held-out.md](held-out.md). Two more kinds of networks have their own pages: [any street layout](street-layouts.md) and [turning traffic](turning.md).

- **Best plan** is the best fixed plan known for that row, with its own split and offset at every junction (`plans.json`). It was searched on train seeds 0 to 19 and is stronger than `fixed_tuned` on the 3x3.
- **Plan and cars** is a hand-written controller that follows the plan's clock and leaves it when the cars it sees give a reason. It is tuned for each row. It is not part of this repository.
- **Imperfect drivers** are SUMO's defaults: `sigma` 0.5 and `speedDev` 0.1. Plans and controller are tuned again for them.

## Greens of at least 10 s

### Perfect drivers

| Demand | Best plan | Plan and cars | Networks | Networks against the plan |
| --- | ---: | ---: | ---: | ---: |
| 2x2 balanced | 7.64 | 7.68 | 6.34 | -17% |
| 2x2 rush | 9.62 | 9.72 | 8.05 | -16% |
| 2x2 shifting | 9.16 | 9.16 | 7.63 | -17% |
| 3x3 balanced | 7.67 | 7.37 | 6.65 | -13% |
| 3x3 rush | 10.51 | 10.53 | 9.28 | -12% |
| 3x3 shifting | 9.89 | 9.89 | 8.62 | -13% |

### Imperfect drivers

| Demand | Best plan | Plan and cars | Networks | Networks against the plan |
| --- | ---: | ---: | ---: | ---: |
| 2x2 balanced | 13.49 | 12.43 | 10.89 | -19% |
| 2x2 rush | 16.97 | 16.22 | 14.81 | -13% |
| 2x2 shifting | 16.02 | 15.31 | 13.76 | -14% |
| 3x3 balanced | 15.80 | 14.79 | 13.35 | -16% |
| 3x3 rush | 20.84 | 20.56 | 19.04 | -9% |
| 3x3 shifting | 19.52 | 19.16 | 17.56 | -10% |

## Greens of at least 7 s

This is a second benchmark, not better learning. In rush the shorter minimum helps the fixed plans as much as the networks, so compare only within one version.

### Perfect drivers

| Demand | Best plan | Plan and cars | Networks | Networks against the plan |
| --- | ---: | ---: | ---: | ---: |
| 2x2 balanced | 7.64 | 6.94 | 5.63 | -26% |
| 2x2 rush | 7.26 | 7.24 | 6.32 | -13% |
| 2x2 shifting | 7.45 | 7.27 | 6.12 | -18% |
| 3x3 balanced | 7.50 | 7.22 | 6.27 | -16% |
| 3x3 rush | 7.59 | 7.57 | 6.78 | -11% |
| 3x3 shifting | 7.57 | 7.49 | 6.67 | -12% |

### Imperfect drivers

| Demand | Best plan | Plan and cars | Networks | Networks against the plan |
| --- | ---: | ---: | ---: | ---: |
| 2x2 balanced | 13.49 | 12.12 | 10.40 | -23% |
| 2x2 rush | 14.28 | 14.05 | 12.78 | -11% |
| 2x2 shifting | 13.99 | 13.74 | 12.15 | -13% |
| 3x3 balanced | 15.80 | 14.62 | 13.08 | -17% |
| 3x3 rush | 17.58 | 17.39 | 16.29 | -7% |
| 3x3 shifting | 17.12 | 16.89 | 15.48 | -10% |

## What this does not show

- The networks were trained on straight traffic and 200 m streets. On 300 m and 400 m streets with perfect drivers, fixed plans tuned for those streets are clearly better. [Another network](street-layouts.md) handles those.
- Most of the gain over the earlier grid policies comes from seeing the position of every car near a light instead of a count per road, and from far more simulated training.
- The networks were trained on a fast copy of the simulator. It follows SUMO's source, so it and the training code are in [simulator/](../../simulator/README.md) under SUMO's license. The scores can be repeated without it.

## Repeat the scores

```bash
uv run python scripts/validate_grid.py --first-seed 300 --scenario grid_3x3-rush_ew best_plan checkpoints/comparisons/green10
uv run python scripts/validate_grid.py --first-seed 300 --scenario grid_3x3-rush_ew-green7-imperfect best_plan checkpoints/comparisons/green7
```
