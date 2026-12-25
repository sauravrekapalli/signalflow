# SignalFlow

SignalFlow compares traffic-signal controllers in the SUMO simulator. The score is mean per-vehicle timeLoss from tripinfo. A single intersection has one agent. A 2x2 grid has four. A 3x3 grid has nine.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `./scripts/setup.sh` from the repository root. The lockfile installs SUMO 1.29.0 from the `eclipse-sumo` package. SignalFlow opens each episode with its own TraCI session.

Held-out demand uses seeds 900000000 through 900000004. Single-intersection training uses algorithm seeds 0, 1, and 2. 2x2 training uses seeds 0 through 4. 3x3 training uses seeds 0 through 2. Tuned fixed-time plans were selected on the training seeds. The frozen plans are in `src/signalflow/tuned_plans.py`.

The published column is named Mean delay (s). That number is mean tripinfo timeLoss.

## Method

The agent chooses the next green every 5 seconds. Yellow runs for the legal interval before the new green. The observation includes the elapsed green, so a new green is distinct from a green that has already met the minimum.

Stable-Baselines3 PPO was trained first. `src/signalflow/ppo_scratch.py` implements the same update in PyTorch. Shared hyperparameters live in `src/signalflow/ppo_config.py`.

On the grid, an agent's reward is the time loss on the lanes it owns during that decision. It owns its incoming approaches, the lanes inside its junction, and the exits that leave the network there. A lane between two junctions belongs to the downstream junction. The rewards sum to the network time loss.

Grid training divides the reward by a running standard deviation of the discounted return. It does not subtract the mean. The scaled reward is clipped at 10. Held-out scores stay in seconds of tripinfo timeLoss. The single-intersection trainer leaves its reward in seconds.

The grid scenarios also exist in a second version, in which a green may end after 7 s instead of 10 s. Its names end in `-green7`, for example `grid_3x3-rush_ew-green7`, and it has its own fixed plans. Compare scores only within one version, because in rush the shorter minimum helps fixed plans as much as learned policies.

## Results

### Single intersection

These rows are the summary table in `results/heldout.md`. Baseline std is across the five demand seeds. PPO std is across the three training seeds.

East-west rush.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) | std p95 |
| --- | ---: | ---: | ---: | ---: |
| fixed_time | 15.473 | 0.571 | 36.966 | 0.440 |
| fixed_tuned | 7.675 | 0.234 | 20.658 | 1.146 |
| max_pressure | 9.923 | 0.523 | 23.830 | 1.298 |
| random | 16.717 | 1.818 | 41.906 | 9.119 |
| ppo | 8.648 | 0.518 | 19.669 | 0.779 |
| ppo_scratch | 8.532 | 0.310 | 19.418 | 0.419 |

`ppo` is Stable-Baselines3. `ppo_scratch` is the PyTorch update. Scratch mean timeLoss is 8.532 s. The tuned plan is 7.675 s. Max-pressure is 9.923 s.

Balanced demand.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) | std p95 |
| --- | ---: | ---: | ---: | ---: |
| fixed_time | 12.577 | 0.292 | 36.458 | 0.443 |
| fixed_tuned | 7.525 | 0.256 | 18.150 | 0.548 |
| max_pressure | 7.427 | 0.094 | 17.750 | 0.000 |
| random | 7.857 | 0.150 | 18.858 | 0.241 |
| ppo | 7.525 | 0.000 | 18.150 | 0.000 |
| ppo_scratch | 7.525 | 0.000 | 18.150 | 0.000 |

On balanced demand, SB3 and scratch match the tuned plan at 7.525 s. Max-pressure is 7.427 s.

### 2x2 grid

These rows are the summary table in `results/heldout_grid_timeloss_norm.md`. Baseline std is across the five demand seeds. PPO std is across the five training seeds. The reward during training was time loss divided by the running return standard deviation.

Balanced demand.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) |
| --- | ---: | ---: | ---: |
| fixed_time | 19.672 | 0.321 | 37.614 |
| fixed_tuned | 7.671 | 0.222 | 18.166 |
| max_pressure | 14.661 | 0.230 | 31.182 |
| random | 16.644 | 1.044 | 33.350 |
| ppo_independent | 8.724 | 0.170 | 19.008 |
| ppo_shared | 9.477 | 0.104 | 22.090 |
| ppo_neighbors | 8.762 | 0.140 | 19.181 |

Independent is 8.724 s. Neighbors is 8.762 s. Shared is 9.477 s. The tuned plan is 7.671 s and beats all three. Max-pressure is 14.661 s.

East-west rush.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) |
| --- | ---: | ---: | ---: |
| fixed_time | 26.875 | 0.660 | 49.234 |
| fixed_tuned | 9.336 | 0.322 | 20.008 |
| max_pressure | 21.616 | 2.061 | 45.598 |
| random | 35.282 | 8.587 | 77.446 |
| ppo_independent | 10.781 | 0.130 | 36.450 |
| ppo_shared | 10.704 | 0.089 | 36.813 |
| ppo_neighbors | 10.673 | 0.156 | 35.714 |

Neighbors is 10.673 s, shared is 10.704 s, and independent is 10.781 s. The three arms sit within about a tenth of a second of each other. The tuned plan is 9.336 s and beats all three. Its p95 is 20.008 s, against 35.714 s, 36.813 s, and 36.450 s for neighbors, shared, and independent.

### 3x3 grid

These rows are the summary table in `results/heldout_grid_3x3.md`. The three `ppo_` arms trained on the 3x3 for 102,400 steps on training seeds 0 through 2. The `zeroshot_grid_2x2` rows are the 2x2 policies above, 153,600 steps and five seeds, run on the 3x3 without retraining. Baseline std is across the five demand seeds. PPO std is across the training seeds.

Balanced demand.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) |
| --- | ---: | ---: | ---: |
| fixed_time | 50.067 | 0.603 | 75.290 |
| fixed_tuned | 7.917 | 0.125 | 18.786 |
| max_pressure | 21.718 | 0.915 | 41.306 |
| random | 24.082 | 1.409 | 43.674 |
| ppo_independent | 10.965 | 0.576 | 24.439 |
| ppo_shared | 11.182 | 0.186 | 25.705 |
| ppo_neighbors | 10.767 | 0.400 | 24.383 |
| ppo_shared_zeroshot_grid_2x2 | 10.892 | 0.287 | 24.719 |
| ppo_neighbors_zeroshot_grid_2x2 | 10.299 | 0.309 | 22.471 |

East-west rush.

| Controller | Mean timeLoss (s) | std | Mean p95 (s) |
| --- | ---: | ---: | ---: |
| fixed_time | 54.295 | 0.476 | 76.414 |
| fixed_tuned | 10.923 | 0.400 | 22.360 |
| max_pressure | 36.673 | 2.653 | 71.906 |
| random | 47.077 | 7.270 | 94.262 |
| ppo_independent | 15.438 | 0.208 | 51.182 |
| ppo_shared | 15.203 | 0.217 | 49.707 |
| ppo_neighbors | 15.065 | 0.187 | 47.047 |
| ppo_shared_zeroshot_grid_2x2 | 15.162 | 0.045 | 48.527 |
| ppo_neighbors_zeroshot_grid_2x2 | 15.141 | 0.164 | 47.989 |

The tuned fixed plan is the best controller on both scenarios, on the mean and on the p95. On balanced demand it is 7.917 s, and the best learned policy is 10.299 s. On rush it is 10.923 s against 15.065 s. Every learned policy beats fixed time, max-pressure, and random.

Training on the 3x3 did not clearly beat reusing the 2x2 policy. Neighbors is 10.767 s trained and 10.299 s transferred on balanced demand, and 15.065 s against 15.141 s on rush. The transferred policies had more steps and more seeds, so this is not an even comparison.

The tuned grid plans use short greens with each junction half a cycle from its neighbors. The 3x3 plans are 11 s and 11 s on balanced demand, and 10 s north-south and 14 s east-west on rush. The 2x2 plans are 10 s and 10 s, and the same 10 s and 14 s. They were chosen on training seeds 0, 1, and 2. An earlier search picked the split before the offset and never tried that shape. It froze 2x2 plans that scored 19.672 s and 12.631 s on the held-out seeds, and the learned policies beat those.

### Networks that see where the cars are

The policies above see one number per road. The networks in `checkpoints/comparisons` see the position and speed of every car near a light, decide every second, and were trained on far more simulated traffic. One network per training run drives all demands, with perfect drivers and with SUMO's default ones. On the held-out seeds every one of the 24 cases (two grids, three demands, two kinds of drivers, greens of at least 10 s or 7 s) goes to the networks. With 10 s greens their mean delay is 9 to 19% below the best fixed plan known for that case, and with 7 s greens 7 to 27% below plans searched for 7 s. See [results/networks/README.md](results/networks/README.md), which also has a hand-written controller that sees the cars.

All held-out scores of these networks are in [results/networks/held-out.md](results/networks/held-out.md).

Two further kinds of networks go beyond the 200 m grids with straight traffic:

- **Any street layout.** Two training runs, scored on twelve layouts from 2x2 to 4x4 lights with streets of 100 to 400 m that were not in the training. Their mean delay is 9% below the best fixed plans on average, and lower in 88 of 96 comparisons. The plan is clearly better on one layout: an uneven 4x4 in rush with perfect drivers, where the networks' mean is 19% higher. See [results/networks/street-layouts.md](results/networks/street-layouts.md).
- **Turning traffic.** At every light 10% of the cars turn left and 10% turn right. A waiting left turn blocks its lane, and in rush the other controllers jam. Mean delay is 25 to 71% below a max-pressure rule tuned for each case, the strongest opponent, and no car is left unfinished. See [results/networks/turning.md](results/networks/turning.md).

These networks were trained on a fast copy of the simulator. It follows SUMO's source, so it and the training code are in [simulator/](simulator/README.md) under SUMO's license. Every score here is from SUMO itself, and the scripts named on those pages repeat the scores of the networks. The hand-written opponents run in a separate program that is not in this repository.

## Figures

`uv run python scripts/make_figures.py` reads the committed tables and writes PNGs under `docs/figures/`.

![Single intersection rush, mean and p95 timeLoss](docs/figures/single-rush.png)

The error bars are the std column in `results/heldout.md`.

![Scratch PPO training curve on single-intersection rush](docs/figures/scratch-rush-curve.png)

The vertical axis is mean lane waiting time during training, smoothed over 10 episodes. Held-out timeLoss for these seeds is the rush table above.

![2x2 grid mean timeLoss](docs/figures/grid.png)

The error bars are the std column in `results/heldout_grid_timeloss_norm.md`.

![3x3 grid mean timeLoss](docs/figures/grid-3x3.png)

The error bars are the std column in `results/heldout_grid_3x3.md`.

## What went wrong

The first grid reward was the change in lane waiting time. A 10 s green keeps that waiting small. Tripinfo timeLoss still counts delay inside the junction and on the exits. In `results/heldout_grid.md`, every balanced learned policy scores 20.423 s mean timeLoss and 31.458 s p95. That score is the plan that switches on every decision.

The next grid reward was time loss in seconds, without a running scale. In `results/heldout_grid_timeloss.md` the balanced policies are again 20.423 s. On the shared balanced seed 0 checkpoint, the value head predicted -475.76 at every decision on held-out seed 900000000. The last update had value loss 16940 and explained variance 1.0e-7. [DESIGN.md](DESIGN.md) records that measurement. Advantages were already normalized inside each minibatch. Grid training now divides the reward by the running return standard deviation.

A Mac run then started two grid trainings at once, five SUMO processes each. The port probe closed its socket before SUMO bound the port, so two workers could receive the same port. SUMO quit, and the client retried the dead port for 31 seconds. Neighbors rush wrote no checkpoints. The launch now holds a lock until its own SUMO accepts the connection, and it tries a new port when SUMO has already quit. The rerun with that fix is the 2x2 table above. Balanced policies are no longer at 20.423 s.

## Reproduce

```bash
./scripts/setup.sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run python scripts/make_figures.py
```

`scripts/run_m4_mac.sh` trains scratch PPO on the single intersection and writes `results/heldout.md`. `scripts/run_m5_norm_mac.sh` trains the three grid arms with the return-std scale and writes `results/heldout_grid_timeloss_norm.md`. That run recorded `wall_seconds=2140` in `results/m5_norm.done`. `scripts/run_m7_3x3_mac.sh` trains and scores the 3x3 arms and writes `results/heldout_grid_3x3.md`. It recorded `wall_seconds=8032` in `results/m7_3x3.done`. `uv run python -m signalflow.tune --scenario grid_3x3-balanced` repeats the 3x3 plan search. GitHub Actions runs the tests and the linters. It does not run the Mac scripts.

The reasons for the environment and the update are in [DESIGN.md](DESIGN.md). The run log is in [PROGRESS.md](PROGRESS.md).

## License

This repository is MIT, except the folder [simulator/](simulator/README.md), which is EPL-2.0 because it contains code translated from SUMO. SUMO itself is EPL-2.0 OR GPL-2.0-or-later. `uv sync` installs the SUMO binaries. This repository does not vendor them.
