# SignalFlow

SignalFlow compares traffic-signal controllers in the SUMO simulator. Each intersection is one agent. The comparison is per-vehicle delay. The runnable controllers are a static program, a plan tuned on training seeds, max-pressure, a seeded random controller, and a PPO policy trained on the single-intersection environment.

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the repository root:

```bash
./scripts/setup.sh
```

The script creates the environment from `uv.lock` and prints the SUMO version. The locked simulator is SUMO 1.29.0 from the `eclipse-sumo` package.

Run the tests:

```bash
uv run pytest
```

Lint:

```bash
uv run ruff check .
uv run ruff format --check .
```

GitHub Actions runs those same commands on Ubuntu, with no display.

## Run

Print traffic-light ids, phases, and lane counts, then repeat a short episode on one seed:

```bash
uv run signalflow-inspect
```

You should see one traffic light (`A0`) on the single intersection and four (`A0`, `A1`, `B0`, `B1`) on the 2x2 grid. The two runs with the same seed print `identical=True`.

Print delay for the four official scenarios on held-out seed `900000000`:

```bash
uv run signalflow-fixed-time
```

Add `--work-dir DIR` to keep the network, route file, and `tripinfo.xml`. The numbers from that command are in [PROGRESS.md](PROGRESS.md). The reasons for the setup are in [DESIGN.md](DESIGN.md).

Score the four controllers on five held-out seeds. This reruns 80 simulated hours:

```bash
uv run signalflow-baselines
```

The plans were chosen with `python -m signalflow.tune` on train seeds 0, 1, and 2. That search is not part of the test run. The frozen plans are in `src/signalflow/tuned_plans.py`.

The single-intersection comparison is `scripts/run_m4_mac.sh`. It trains from-scratch PPO (`--algorithm scratch`) on both single-intersection scenarios, three algorithm seeds, 150,000 steps, then scores the baselines, the Stable-Baselines3 checkpoints, and the scratch checkpoints on the five held-out seeds.

The next grid run is `scripts/run_m5_norm_mac.sh`. It trains the same three arms for 153,600 steps on the time-loss reward divided by the running return std. `scripts/run_m5_reward_mac.sh` is the unnormalized time-loss table, and `scripts/run_m5_fix_mac.sh` is the waiting-reward table. CI runs short smoke trainings instead of these scripts. [DESIGN.md](DESIGN.md) walks through the from-scratch update and the multi-agent choices.

## Results

`results/heldout.md` is the single-intersection table, including `ppo_scratch`. `results/heldout_grid.md` is the 2x2 waiting-reward table. `results/heldout_grid_timeloss.md` is the unnormalized time-loss retrain. `results/heldout_grid_timeloss_norm.md` is the return-std retrain, and it is not in the repo until that script has run. Do not retype any of them, and do not replace `results/heldout.md` with a grid table. The CartPole check is `results/cartpole/summary.json` and `results/figures/cartpole-ppo-scratch.png`.

## Layout

| Path | What it owns |
| --- | --- |
| `src/signalflow/domain.py` | Seeds, scenarios, trips, and the result types |
| `src/signalflow/scenarios.py` | Network generation and seeded departures |
| `src/signalflow/metrics.py` | Tripinfo parsing and delay |
| `src/signalflow/runner.py` | The static TraCI episode loop |
| `src/signalflow/signals.py` | Phase strings and the green/yellow state machine |
| `src/signalflow/controllers.py` | Tuned plans, max-pressure, and random |
| `src/signalflow/control.py` | Controlled episodes, one request per junction |
| `src/signalflow/env.py` | The single-intersection Gymnasium environment |
| `src/signalflow/grid_env.py` | The 2x2 environment, four agents, local time-loss reward |
| `src/signalflow/tuned_plans.py` | Plans selected on the train seeds |
| `src/signalflow/ppo_config.py` | Frozen PPO hyperparameters |
| `src/signalflow/train.py` | Stable-Baselines3 PPO on train seeds |
| `src/signalflow/ppo_scratch.py` | The same PPO, in plain PyTorch |
| `src/signalflow/ppo_grid.py` | Independent, shared, and neighbor-queue PPO on the 2x2 |
| `src/signalflow/harness.py` | Held-out evaluation and the JSON record |
| `src/signalflow/cli.py` | Inspect, baselines, train, eval, and the report |
| `scripts/run_m4_mac.sh` | Train `ppo_scratch`, then held-out eval against the baselines and SB3 |
| `scripts/run_m5_mac.sh` | The first grid run, 49,152 steps, three seeds |
| `scripts/run_m5_fix_mac.sh` | The waiting-reward retrain, 153,600 steps, five seeds |
| `scripts/run_m5_reward_mac.sh` | Retrain the three grid arms on the time-loss reward |
| `scripts/run_m5_norm_mac.sh` | Retrain again with the return-std reward scale |
| `tests/` | Behavior tests, including real SUMO runs |

## License

This repository is MIT. SUMO itself is EPL-2.0 OR GPL-2.0-or-later. `uv sync` installs the SUMO binaries. This repository does not vendor them.
