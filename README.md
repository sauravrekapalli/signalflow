# SignalFlow

SignalFlow compares traffic-signal controllers in the SUMO simulator. Each intersection is one agent. The comparison is per-vehicle delay. The runnable baselines are a static program, a plan tuned on training seeds, max-pressure, and a seeded random controller. There is also a Gymnasium environment for one intersection. It does not train a policy.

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
| `src/signalflow/cli.py` | `signalflow-inspect`, `signalflow-fixed-time`, `signalflow-baselines` |
| `tests/` | Behavior tests, including real SUMO runs |

## License

This repository is MIT. SUMO itself is EPL-2.0 OR GPL-2.0-or-later. `uv sync` installs the SUMO binaries. This repository does not vendor them.
