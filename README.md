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

The full PPO training and the held-out comparison are `scripts/run_m3_5_mac.sh`. It trains both single-intersection scenarios, three algorithm seeds, 150,000 steps, then scores every baseline and the checkpoints on the five held-out seeds. The observation includes how long the current green has already run. Checkpoints from the earlier script do not. CI runs a short smoke training instead of that script. [DESIGN.md](DESIGN.md) records why the balanced policy matched tuned fixed-time, and why the reward and the budget were left as they were.

## Results

`results/heldout.md` in this tree is the Milestone 3 run. After `scripts/run_m3_5_mac.sh`, that file, `results/records/`, and `results/figures/` are the new run. Commit those files. Do not retype the numbers.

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
| `src/signalflow/tuned_plans.py` | Plans selected on the train seeds |
| `src/signalflow/ppo_config.py` | Frozen PPO hyperparameters |
| `src/signalflow/train.py` | PPO training on train seeds |
| `src/signalflow/harness.py` | Held-out evaluation and the JSON record |
| `src/signalflow/cli.py` | Inspect, baselines, train, eval, and the report |
| `scripts/run_m3_5_mac.sh` | Retrain PPO with the green clock, then held-out eval |
| `tests/` | Behavior tests, including real SUMO runs |

## License

This repository is MIT. SUMO itself is EPL-2.0 OR GPL-2.0-or-later. `uv sync` installs the SUMO binaries. This repository does not vendor them.
