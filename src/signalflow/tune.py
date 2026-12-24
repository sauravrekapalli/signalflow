"""Search fixed plans on training seeds only.

Run ``python -m signalflow.tune``. The winners are copied into
``tuned_plans.py``. This module is not part of the test run, and it has no
way to take a held-out seed: ``train_mean_delay`` rejects ``EvalSeed`` before
SUMO starts.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from signalflow.control import run_controlled
from signalflow.controllers import FixedPlan, FixedPlanController
from signalflow.domain import DemandName, NetworkLayout, Scenario, TrainSeed
from signalflow.metrics import summarize

# The three seeds the search is allowed to see. Held-out starts at 900_000_000.
TRAIN_TUNE_SEEDS = (TrainSeed(0), TrainSeed(1), TrainSeed(2))

# Free-flow time on an internal grid edge is 185.6 / 13.89 ≈ 13.4 s.
# 13 and 14 bracket that. 0 is no wave. The sign is the direction of the wave.
_TRAVEL_OFFSETS = (-14, -13, 0, 13, 14)


def split_candidates(demand: DemandName) -> tuple[FixedPlan, ...]:
    if demand is DemandName.BALANCED:
        greens = (20, 30, 40, 50)
        pairs = [(ns, ew) for ns in greens for ew in greens]
    elif demand is DemandName.RUSH_EW:
        pairs = [(ns, ew) for ns in (10, 20, 30) for ew in (20, 30, 40, 50, 60)]
    else:
        raise AssertionError(demand)
    return tuple(FixedPlan(ns, ew) for ns, ew in pairs)


def offset_candidates(plan: FixedPlan) -> tuple[FixedPlan, ...]:
    """Travel-time offsets, plus half a cycle, on both axes."""

    half = plan.cycle_s // 2
    offsets = tuple(dict.fromkeys((*_TRAVEL_OFFSETS, half, -half)))
    return tuple(
        FixedPlan(plan.ns_green_s, plan.ew_green_s, ew_offset, ns_offset)
        for ew_offset in offsets
        for ns_offset in offsets
    )


def half_cycle_candidates(demand: DemandName) -> tuple[FixedPlan, ...]:
    """Short greens with every junction half a cycle from its neighbors.

    Splits scored at offset 0 rank short cycles last on a grid, because the
    same platoon meets a red at each junction. The split and the offset have
    to be searched together. Half a cycle on both axes serves both directions
    of a street, since plus and minus half a cycle are the same offset.
    """

    if demand is DemandName.BALANCED:
        pairs = [(ns, ew) for ns in (10, 11, 12) for ew in (10, 11, 12)]
    elif demand is DemandName.RUSH_EW:
        pairs = [(ns, ew) for ns in (10, 11) for ew in (12, 13, 14, 15, 16, 18, 20)]
    else:
        raise AssertionError(demand)
    plans = []
    for ns, ew in pairs:
        half = FixedPlan(ns, ew).cycle_s // 2
        plans.append(FixedPlan(ns, ew, half, half))
    return tuple(plans)


def train_mean_delay(
    plan: FixedPlan,
    scenario: Scenario,
    seeds: tuple[TrainSeed, ...],
    work_dir: Path,
) -> float:
    """Mean of per-seed mean delay. Incomplete runs score as infinity.

    Every seed is checked before the first directory is created.
    """

    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError("tuning takes a TrainSeed")
    if not seeds:
        raise ValueError("tuning needs at least one TrainSeed")
    total = 0.0
    for seed in seeds:
        trips = run_controlled(
            scenario,
            seed,
            work_dir / str(seed.value),
            FixedPlanController(plan),
        )
        metrics = summarize(trips)
        if not metrics.complete or metrics.mean_time_loss_s is None:
            return float("inf")
        total += metrics.mean_time_loss_s
    return total / len(seeds)


def select_plan(
    scenario: Scenario,
    candidates: tuple[FixedPlan, ...],
    seeds: tuple[TrainSeed, ...],
    work_root: Path,
) -> tuple[FixedPlan, float]:
    """Pick the lowest train delay. Ties prefer an even split and small offsets."""

    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError("tuning takes a TrainSeed")
    if not candidates:
        raise ValueError("no candidates")
    ranked: list[tuple[tuple[float, int, int, int, int], FixedPlan, float]] = []
    for index, plan in enumerate(candidates):
        score = train_mean_delay(plan, scenario, seeds, work_root / f"c{index}")
        key = (
            score,
            abs(plan.ns_green_s - plan.ew_green_s),
            abs(plan.ew_offset_s) + abs(plan.ns_offset_s),
            plan.ns_green_s,
            plan.ew_green_s,
        )
        ranked.append((key, plan, score))
    _key, plan, score = min(ranked, key=lambda item: item[0])
    return plan, score


def _score_task(task: tuple[object, ...]) -> tuple[object, ...]:
    layout, demand, horizon, insert_end, ns, ew, ew_offset, ns_offset, seed, work = task
    scenario = Scenario(
        layout=NetworkLayout(layout),
        demand=DemandName(demand),
        horizon_s=int(horizon),
        insert_end_s=int(insert_end),
    )
    plan = FixedPlan(int(ns), int(ew), int(ew_offset), int(ns_offset))
    trips = run_controlled(
        scenario,
        TrainSeed(int(seed)),
        Path(str(work)),
        FixedPlanController(plan),
    )
    metrics = summarize(trips)
    delay = None
    if metrics.complete and metrics.mean_time_loss_s is not None:
        delay = metrics.mean_time_loss_s
    return (
        plan.ns_green_s,
        plan.ew_green_s,
        plan.ew_offset_s,
        plan.ns_offset_s,
        int(seed),
        delay,
        metrics.unfinished,
        metrics.throughput,
    )


def search(
    scenario: Scenario,
    candidates: tuple[FixedPlan, ...],
    seeds: tuple[TrainSeed, ...],
    work_root: Path,
    *,
    workers: int,
) -> tuple[FixedPlan, float, list[tuple[object, ...]]]:
    """Parallel train-seed search. Refuses an eval seed before any task starts."""

    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError("tuning takes a TrainSeed")
    tasks = []
    for plan in candidates:
        for seed in seeds:
            directory = work_root / (
                f"ns{plan.ns_green_s}-ew{plan.ew_green_s}"
                f"-eo{plan.ew_offset_s}-no{plan.ns_offset_s}"
                f"/{seed.value}"
            )
            tasks.append(
                (
                    scenario.layout.value,
                    scenario.demand.value,
                    scenario.horizon_s,
                    scenario.insert_end_s,
                    plan.ns_green_s,
                    plan.ew_green_s,
                    plan.ew_offset_s,
                    plan.ns_offset_s,
                    seed.value,
                    str(directory),
                )
            )
    results: list[tuple[object, ...]] = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_score_task, task) for task in tasks]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{scenario.name} ns={result[0]} ew={result[1]} "
                f"eo={result[2]} no={result[3]} seed={result[4]} "
                f"delay={result[5]} unfinished={result[6]}",
                flush=True,
            )
    by_plan: dict[tuple[int, int, int, int], list[float | None]] = {}
    for ns, ew, eo, no, _seed, delay, _unfinished, _throughput in results:
        by_plan.setdefault((int(ns), int(ew), int(eo), int(no)), []).append(
            None if delay is None else float(delay)
        )
    ranked: list[tuple[tuple[float, int, int, int, int], FixedPlan, float]] = []
    for key, delays in by_plan.items():
        plan = FixedPlan(key[0], key[1], key[2], key[3])
        if any(item is None for item in delays) or len(delays) != len(seeds):
            score = float("inf")
        else:
            score = sum(float(item) for item in delays) / len(delays)
        sort_key = (
            score,
            abs(plan.ns_green_s - plan.ew_green_s),
            abs(plan.ew_offset_s) + abs(plan.ns_offset_s),
            plan.ns_green_s,
            plan.ew_green_s,
        )
        ranked.append((sort_key, plan, score))
    _key, plan, score = min(ranked, key=lambda item: item[0])
    return plan, score, results


def main(argv: list[str] | None = None) -> None:
    import argparse
    import os
    import tempfile

    from signalflow.scenarios import official_scenarios

    specs = official_scenarios()
    parser = argparse.ArgumentParser(description="Search fixed plans on the training seeds.")
    parser.add_argument("--scenario", choices=[spec.name for spec in specs])
    args = parser.parse_args(argv)
    if args.scenario is not None:
        specs = tuple(spec for spec in specs if spec.name == args.scenario)
    workers = min(4, os.cpu_count() or 1)
    with tempfile.TemporaryDirectory(prefix="signalflow-tune-") as directory:
        root = Path(directory)
        for spec in specs:
            if spec.layout is NetworkLayout.GRID_3X3:
                plan, score, _rows = search(
                    spec,
                    half_cycle_candidates(spec.demand),
                    TRAIN_TUNE_SEEDS,
                    root / spec.name / "half-cycle",
                    workers=workers,
                )
                print(f"HALF-CYCLE {spec.name} {plan} train_mean={score:.3f}", flush=True)
                continue
            plan, score, _rows = search(
                spec,
                split_candidates(spec.demand),
                TRAIN_TUNE_SEEDS,
                root / spec.name / "split",
                workers=workers,
            )
            print(f"SPLIT {spec.name} {plan} train_mean={score:.3f}", flush=True)
            if spec.layout.is_grid:
                plan, score, _rows = search(
                    spec,
                    offset_candidates(plan),
                    TRAIN_TUNE_SEEDS,
                    root / spec.name / "offset",
                    workers=workers,
                )
                print(f"OFFSET {spec.name} {plan} train_mean={score:.3f}", flush=True)


if __name__ == "__main__":
    main()
