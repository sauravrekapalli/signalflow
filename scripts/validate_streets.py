"""Score one network for all street layouts, or the best fixed plans, in SUMO.

The layouts and plans are in ``results/networks/street-layouts.json``. The
delay counts every car, finished or not, and its wait to enter.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from signalflow.approach_control import build_street_grid
from signalflow.controllers import FixedPlanController
from signalflow.domain import YELLOW_S, DemandName, EvalSeed, TrainSeed
from signalflow.evaluate import HELDOUT_SEEDS
from signalflow.scenarios import (
    OFFICIAL_HORIZON_S,
    OFFICIAL_INSERT_END_S,
    corridors,
    departures,
)
from signalflow.street_policy import StreetPolicy, run_street_hour
from signalflow.turning import PERFECT_DRIVERS, SUMO_DRIVERS, HourScore

LAYOUTS = Path(__file__).parents[1] / "results/networks/street-layouts.json"
VALIDATION_SEEDS = tuple(range(300, 310))
_DRIVERS = {"perfect": PERFECT_DRIVERS, "imperfect": SUMO_DRIVERS}


@dataclass(frozen=True)
class LayoutPlan:
    """A fixed plan for a grid that need not be square."""

    timings: dict[str, tuple[int, int, int]]

    def timing_for(self, light: str) -> tuple[int, int, int]:
        return self.timings[light]


def _streets(ew: list[list[float]], ns: list[list[float]]) -> dict[str, float]:
    """The length of every street by edge id, in both directions."""

    columns, rows = len(ns), len(ew)

    def name(column: int, row: int) -> str:
        if column in (-1, columns):
            return f"{'left' if column < 0 else 'right'}{row}"
        if row in (-1, rows):
            return f"{'bottom' if row < 0 else 'top'}{column}"
        return f"{chr(ord('A') + column)}{row}"

    ends = [
        ((name(k - 1, row), name(k, row)), length)
        for row, lengths in enumerate(ew)
        for k, length in enumerate(lengths)
    ] + [
        ((name(column, k - 1), name(column, k)), length)
        for column, lengths in enumerate(ns)
        for k, length in enumerate(lengths)
    ]
    return {a + b: length for pair, length in ends for a, b in (pair, pair[::-1])}


def _plan(layout: dict, scenario: str) -> FixedPlanController:
    cycle_s, greens_s, offsets_s = layout["plans"][scenario]
    lights = [
        f"{chr(ord('A') + c)}{r}"
        for c in range(len(layout["ns"]))
        for r in range(len(layout["ew"]))
    ]
    return FixedPlanController(
        LayoutPlan(
            {
                light: (green_s, cycle_s - green_s - 2 * YELLOW_S, offset_s)
                for light, green_s, offset_s in zip(lights, greens_s, offsets_s, strict=True)
            }
        )
    )


def _score(job: tuple[str, str, str, str, TrainSeed | EvalSeed]) -> HourScore:
    source, name, demand, drivers, seed = job
    layout = json.loads(LAYOUTS.read_text())["layouts"][name]
    ew, ns = layout["ew"], layout["ns"]
    with tempfile.TemporaryDirectory(prefix="signalflow-streets-") as directory:
        work = Path(directory)
        net_path = build_street_grid(ew[0], ns[0], work / "net.xml", _streets(ew, ns))
        cars = departures(corridors(net_path), DemandName(demand), seed, OFFICIAL_INSERT_END_S)
        scenario = demand if drivers == "perfect" else f"{demand}-{drivers}"
        plan = source == "best_plan"
        controller = _plan(layout, scenario) if plan else StreetPolicy.load(Path(source))
        return run_street_hour(
            net_path,
            cars,
            controller,
            work / "run",
            seed=seed.value,
            horizon_s=OFFICIAL_HORIZON_S,
            drivers=_DRIVERS[drivers],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    layouts = tuple(json.loads(LAYOUTS.read_text())["layouts"])
    parser.add_argument("--layout", action="append", choices=layouts, help="All by default.")
    parser.add_argument("--demand", choices=("balanced", "rush_ew"), action="append")
    parser.add_argument("--drivers", choices=tuple(_DRIVERS), action="append")
    parser.add_argument("--seeds", type=int, nargs="+", default=VALIDATION_SEEDS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("sources", nargs="+", help='Network files, or "best_plan".')
    parser.add_argument("--held-out", action="store_true", help="Score the held-out seeds.")
    args = parser.parse_args()
    seeds = HELDOUT_SEEDS if args.held_out else [TrainSeed(seed) for seed in args.seeds]
    groups = [
        (source, name, demand, drivers)
        for name in args.layout or layouts
        for demand in args.demand or ("balanced", "rush_ew")
        for drivers in args.drivers or _DRIVERS
        for source in args.sources
    ]
    jobs = [(*group, seed) for group in groups for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = pool.map(_score, jobs)
        for source, name, demand, drivers in groups:
            rows = [next(scores) for _seed in seeds]
            print(
                f"{name}, {demand}, {drivers}: {source}"
                f" mean={statistics.mean(r.mean_delay_s for r in rows):.3f}"
                f" p95={statistics.mean(r.p95_delay_s for r in rows):.3f}"
                f" unfinished={sum(r.unfinished for r in rows)}/{sum(r.cars for r in rows)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
