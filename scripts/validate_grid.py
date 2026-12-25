"""Score grid checkpoints or fixed plans on validation demand.

The seeds sit inside the training range but outside the 20-seed training pool,
so a trainer change is kept or dropped without reading the held-out seeds.
``--held-out`` scores those instead. Use it once, when nothing will change anymore.

A source is a checkpoint directory, a .pt file, a ``fixed_`` controller, or
``best_plan``: the best fixed plan known for the scenario, from
``results/networks/plans.json``. Scenario names ending in ``-imperfect`` have
SUMO's default drivers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from signalflow.domain import ControllerName, EvalSeed, TrainSeed
from signalflow.evaluate import HELDOUT_SEEDS
from signalflow.metrics import summarize
from signalflow.scenarios import scenario_by_name

BEST_PLANS = Path(__file__).parents[1] / "results/networks/plans.json"


def _best_plan(name: str):
    from signalflow.controllers import GridPlan, SwitchingPlanController

    entry = json.loads(BEST_PLANS.read_text())["plans"][name]
    return SwitchingPlanController(
        tuple(
            (start_s, GridPlan(cycle_s, tuple(ns_greens_s), tuple(offsets_s)))
            for start_s, cycle_s, ns_greens_s, offsets_s in entry
        )
    )


def _score(job: tuple[str, str, TrainSeed | EvalSeed]) -> tuple[str, float, float]:
    name, source, seed = job
    spec = scenario_by_name(name)
    with tempfile.TemporaryDirectory(prefix="signalflow-validate-") as directory:
        work = Path(directory) / "run"
        if source == "best_plan" or source.startswith("fixed_"):
            from signalflow.control import run_controlled
            from signalflow.evaluate import make_controller

            if source == "best_plan":
                controller = _best_plan(name)
            else:
                controller = make_controller(ControllerName(source), spec, seed)
            trips = run_controlled(spec, seed, work, controller)
        else:
            from signalflow.ppo_grid import GridPolicy, run_grid_episode
            from signalflow.scenarios import junction_ids

            path = Path(source)
            interval = json.loads(path.with_suffix(".json").read_text())["decision_interval_s"]
            policy = GridPolicy.load(path)
            agents = junction_ids(spec.layout)
            if policy.agents != agents:
                policy = policy.remount(agents)
            trips = run_grid_episode(policy, spec, seed, work, decision_interval_s=interval)
    metrics = summarize(trips)
    if metrics.mean_time_loss_s is None or metrics.p95_time_loss_s is None:
        raise RuntimeError(f"{source} left trips unfinished on {name} seed {seed.value}")
    return source, metrics.mean_time_loss_s, metrics.p95_time_loss_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--first-seed", type=int, default=100, help="First of ten demand seeds.")
    parser.add_argument("--held-out", action="store_true", help="Score the held-out seeds.")
    parser.add_argument(
        "sources",
        nargs="+",
        help="Checkpoint directories, .pt files, a fixed_ controller, or best_plan.",
    )
    args = parser.parse_args()
    groups: dict[str, list[str]] = {}
    for source in args.sources:
        path = Path(source)
        found = sorted(str(item) for item in path.glob("seed-*.pt")) if path.is_dir() else [source]
        if not found:
            parser.error(f"no checkpoints in {source}")
        groups[source] = found
    first = args.first_seed
    seeds = HELDOUT_SEEDS if args.held_out else [TrainSeed(first + k) for k in range(10)]
    jobs = [
        (args.scenario, item, seed) for items in groups.values() for item in items for seed in seeds
    ]
    scores: dict[str, list[tuple[float, float]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source, mean, p95 in pool.map(_score, jobs):
            scores.setdefault(source, []).append((mean, p95))
    for group, items in groups.items():
        means = [statistics.mean(row[0] for row in scores[item]) for item in items]
        p95 = statistics.mean(row[1] for item in items for row in scores[item])
        std = statistics.stdev(means) if len(means) > 1 else 0.0
        per_seed = " ".join(f"{value:.3f}" for value in means)
        print(
            f"{args.scenario} {group} mean={statistics.mean(means):.3f}"
            f" std={std:.3f} p95={p95:.3f} seeds: {per_seed}"
        )


if __name__ == "__main__":
    main()
