# SignalFlow

SignalFlow compares traffic-signal controllers in the SUMO simulator. The score is mean per-vehicle timeLoss from tripinfo. A single intersection has one agent. A 2x2 grid has four.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run `./scripts/setup.sh` from the repository root. The lockfile installs SUMO 1.29.0 from the `eclipse-sumo` package. SignalFlow opens each episode with its own TraCI session.

Held-out demand uses seeds 900000000 through 900000004. Single-intersection training uses algorithm seeds 0, 1, and 2. Grid training uses seeds 0 through 4. Tuned fixed-time plans were selected on the training seeds. The frozen plans are in `src/signalflow/tuned_plans.py`.

The published column is named Mean delay (s). That number is mean tripinfo timeLoss.

## Method

The agent chooses the next green every 5 seconds. Yellow runs for the legal interval before the new green. The observation includes the elapsed green, so a new green is distinct from a green that has already met the minimum.

Stable-Baselines3 PPO was trained first. `src/signalflow/ppo_scratch.py` implements the same update in PyTorch. Shared hyperparameters live in `src/signalflow/ppo_config.py`.

On the grid, an agent's reward is the time loss on the lanes it owns during that decision. It owns its incoming approaches, the lanes inside its junction, and the exits that leave the network there. A lane between two junctions belongs to the downstream junction. The four rewards sum to the network time loss.

Grid training divides the reward by a running standard deviation of the discounted return. It does not subtract the mean. The scaled reward is clipped at 10. Held-out scores stay in seconds of tripinfo timeLoss. The single-intersection trainer leaves its reward in seconds.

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

`results/heldout_grid_timeloss_norm.md` is not on this branch. The cells below stay TODO until that file is committed. `scripts/make_figures.py` skips `docs/figures/grid.png` while the file is missing.

| Scenario | Controller | Mean timeLoss (s) | std | Mean p95 (s) |
| --- | --- | ---: | ---: | ---: |
| grid_2x2-balanced | fixed_time | TODO | TODO | TODO |
| grid_2x2-balanced | fixed_tuned | TODO | TODO | TODO |
| grid_2x2-balanced | max_pressure | TODO | TODO | TODO |
| grid_2x2-balanced | random | TODO | TODO | TODO |
| grid_2x2-balanced | ppo_independent | TODO | TODO | TODO |
| grid_2x2-balanced | ppo_shared | TODO | TODO | TODO |
| grid_2x2-balanced | ppo_neighbors | TODO | TODO | TODO |
| grid_2x2-rush_ew | fixed_time | TODO | TODO | TODO |
| grid_2x2-rush_ew | fixed_tuned | TODO | TODO | TODO |
| grid_2x2-rush_ew | max_pressure | TODO | TODO | TODO |
| grid_2x2-rush_ew | random | TODO | TODO | TODO |
| grid_2x2-rush_ew | ppo_independent | TODO | TODO | TODO |
| grid_2x2-rush_ew | ppo_shared | TODO | TODO | TODO |
| grid_2x2-rush_ew | ppo_neighbors | TODO | TODO | TODO |

## Figures

`uv run python scripts/make_figures.py` reads the committed tables and writes PNGs under `docs/figures/`.

![Single intersection rush, mean and p95 timeLoss](docs/figures/single-rush.png)

The error bars are the std column in `results/heldout.md`.

![Scratch PPO training curve on single-intersection rush](docs/figures/scratch-rush-curve.png)

The vertical axis is mean lane waiting time during training, smoothed over 10 episodes. Held-out timeLoss for these seeds is the rush table above.

The 2x2 bar chart is omitted until `results/heldout_grid_timeloss_norm.md` exists.

## What went wrong

The first grid reward was the change in lane waiting time. A 10 s green keeps that waiting small. Tripinfo timeLoss still counts delay inside the junction and on the exits. In `results/heldout_grid.md`, every balanced learned policy scores 20.423 s mean timeLoss and 31.458 s p95. That score is the plan that switches on every decision.

The next grid reward was time loss in seconds, without a running scale. In `results/heldout_grid_timeloss.md` the balanced policies are again 20.423 s. On the shared balanced seed 0 checkpoint, the value head predicted -475.76 at every decision on held-out seed 900000000. The last update had value loss 16940 and explained variance 1.0e-7. [DESIGN.md](DESIGN.md) records that measurement. Advantages were already normalized inside each minibatch. Grid training now divides the reward by the running return standard deviation.

A Mac run then started two grid trainings at once, five SUMO processes each. The port probe closed its socket before SUMO bound the port, so two workers could receive the same port. SUMO quit, and the client retried the dead port for 31 seconds. Neighbors rush wrote no checkpoints. The launch now holds a lock until its own SUMO accepts the connection, and it tries a new port when SUMO has already quit.

## Reproduce

```bash
./scripts/setup.sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run python scripts/make_figures.py
```

`scripts/run_m4_mac.sh` trains scratch PPO on the single intersection and writes `results/heldout.md`. `scripts/run_m5_norm_mac.sh` trains the three grid arms with the return-std scale and writes `results/heldout_grid_timeloss_norm.md`. GitHub Actions runs the tests and the linters. It does not run the Mac scripts.

The reasons for the environment and the update are in [DESIGN.md](DESIGN.md). The run log is in [PROGRESS.md](PROGRESS.md).

## License

This repository is MIT. SUMO itself is EPL-2.0 OR GPL-2.0-or-later. `uv sync` installs the SUMO binaries. This repository does not vendor them.
