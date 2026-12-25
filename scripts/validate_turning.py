"""Score networks and SUMO's actuated lights on traffic with turning cars.

Uses the validation seeds of ``validate_grid.py``. The delay counts every car,
finished or not, and its wait to enter.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from signalflow.approach_control import run_hour
from signalflow.approach_policy import ApproachPolicy
from signalflow.domain import EvalSeed, TrainSeed
from signalflow.evaluate import HELDOUT_SEEDS
from signalflow.scenarios import build_network, scenario_by_name
from signalflow.turning import (
    PERFECT_DRIVERS,
    SUMO_DRIVERS,
    HourScore,
    TurnShares,
    turning_departures,
)

VALIDATION_SEEDS = tuple(range(100, 110))
_DRIVERS = {"perfect": PERFECT_DRIVERS, "sumo": SUMO_DRIVERS}


def _score(job: tuple[str, str, str, TurnShares, TrainSeed | EvalSeed]) -> HourScore:
    source, name, drivers, shares, seed = job
    spec = scenario_by_name(name)
    with tempfile.TemporaryDirectory(prefix="signalflow-turning-") as directory:
        work = Path(directory)
        net_path = build_network(spec.layout, work / "net.xml")
        cars = turning_departures(net_path, spec.demand, seed, spec.insert_end_s, shares)
        controller = None if source == "actuated" else ApproachPolicy.load(Path(source))
        return run_hour(
            net_path,
            cars,
            controller,
            work / "run",
            seed=seed.value,
            horizon_s=spec.horizon_s,
            drivers=_DRIVERS[drivers],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append", required=True)
    parser.add_argument("--drivers", choices=tuple(_DRIVERS), default="sumo")
    parser.add_argument("--left", type=float, default=0.1)
    parser.add_argument("--right", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=VALIDATION_SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("sources", nargs="+", help='Network files, or "actuated".')
    parser.add_argument("--held-out", action="store_true", help="Score the held-out seeds.")
    args = parser.parse_args()
    seeds = HELDOUT_SEEDS if args.held_out else [TrainSeed(seed) for seed in args.seeds]
    shares = TurnShares(args.left, args.right)
    groups = [(source, name) for name in args.scenario for source in args.sources]
    jobs = [(*group, args.drivers, shares, seed) for group in groups for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = list(pool.map(_score, jobs))
    for k, (source, name) in enumerate(groups):
        rows = scores[k * len(seeds) : (k + 1) * len(seeds)]
        print(
            f"{name} {source} mean={statistics.mean(r.mean_delay_s for r in rows):.3f}"
            f" p95={statistics.mean(r.p95_delay_s for r in rows):.3f}"
            f" unfinished={sum(r.unfinished for r in rows)}/{sum(r.cars for r in rows)}"
        )


if __name__ == "__main__":
    main()
