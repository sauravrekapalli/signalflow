"""Score grid checkpoints or the tuned plan on validation demand.

The seeds sit inside the training range but outside the 20-seed training pool,
so a trainer change is kept or dropped without reading the held-out seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from signalflow.domain import ControllerName, TrainSeed
from signalflow.metrics import summarize
from signalflow.scenarios import scenario_by_name

VALIDATION_SEEDS = tuple(range(100, 110))


def _score(job: tuple[str, str, int]) -> tuple[str, float, float]:
    name, source, seed = job
    spec = scenario_by_name(name)
    with tempfile.TemporaryDirectory(prefix="signalflow-validate-") as directory:
        work = Path(directory) / "run"
        if source == ControllerName.FIXED_TUNED.value:
            from signalflow.control import run_controlled
            from signalflow.evaluate import make_controller

            demand = TrainSeed(seed)
            controller = make_controller(ControllerName.FIXED_TUNED, spec, demand)
            trips = run_controlled(spec, demand, work, controller)
        else:
            from signalflow.ppo_grid import GridPolicy, run_grid_episode
            from signalflow.scenarios import junction_ids

            path = Path(source)
            interval = json.loads(path.with_suffix(".json").read_text())["decision_interval_s"]
            policy = GridPolicy.load(path)
            agents = junction_ids(spec.layout)
            if policy.agents != agents:
                policy = policy.remount(agents)
            trips = run_grid_episode(
                policy, spec, TrainSeed(seed), work, decision_interval_s=interval
            )
    metrics = summarize(trips)
    if metrics.mean_time_loss_s is None or metrics.p95_time_loss_s is None:
        raise RuntimeError(f"{source} left trips unfinished on {name} seed {seed}")
    return source, metrics.mean_time_loss_s, metrics.p95_time_loss_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "sources", nargs="+", help="Checkpoint directories, .pt files, or fixed_tuned."
    )
    args = parser.parse_args()
    groups: dict[str, list[str]] = {}
    for source in args.sources:
        path = Path(source)
        found = sorted(str(item) for item in path.glob("seed-*.pt")) if path.is_dir() else [source]
        if not found:
            parser.error(f"no checkpoints in {source}")
        groups[source] = found
    jobs = [
        (args.scenario, item, seed)
        for items in groups.values()
        for item in items
        for seed in VALIDATION_SEEDS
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
