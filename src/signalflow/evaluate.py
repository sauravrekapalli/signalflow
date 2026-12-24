"""Score controllers on held-out seeds.

``score_episode`` refuses a training seed before it writes a network or starts
SUMO. Fixed-time is the static program. The other three go through the state
machine.
"""

from __future__ import annotations

from pathlib import Path

from signalflow.control import run_controlled
from signalflow.controllers import (
    FixedPlanController,
    MaxPressureController,
    RandomController,
    SignalController,
    SwitchingPlanController,
)
from signalflow.domain import (
    ControllerName,
    EvalSeed,
    Scenario,
    SeedScore,
    TrainSeed,
)
from signalflow.metrics import summarize
from signalflow.runner import run_episode
from signalflow.scoring import aggregate
from signalflow.tuned_plans import switching_plans, tuned_plan

# Five held-out seeds. The published table and the test both use this tuple.
HELDOUT_SEEDS = tuple(EvalSeed(900_000_000 + index) for index in range(5))

BASELINE_CONTROLLERS = (
    ControllerName.FIXED_TIME,
    ControllerName.FIXED_TUNED,
    ControllerName.MAX_PRESSURE,
    ControllerName.RANDOM,
)


def make_controller(
    kind: ControllerName,
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
) -> SignalController:
    if kind is ControllerName.FIXED_TUNED:
        return FixedPlanController(tuned_plan(scenario))
    if kind is ControllerName.FIXED_SWITCHING:
        return SwitchingPlanController(switching_plans(scenario))
    if kind is ControllerName.MAX_PRESSURE:
        return MaxPressureController()
    if kind is ControllerName.RANDOM:
        return RandomController(seed)
    raise ValueError(f"{kind.value} is not a TraCI controller")


def score_episode(
    kind: ControllerName,
    scenario: Scenario,
    seed: EvalSeed,
    work_dir: Path,
) -> SeedScore:
    """One episode. Delay fields stay empty when the run did not finish cleanly."""

    if type(seed) is not EvalSeed:
        raise TypeError("evaluation takes an EvalSeed")
    if kind is ControllerName.FIXED_TIME:
        trips = run_episode(scenario, seed, work_dir)
    else:
        trips = run_controlled(scenario, seed, work_dir, make_controller(kind, scenario, seed))
    metrics = summarize(trips)
    mean = p95 = None
    if (
        metrics.complete
        and metrics.mean_time_loss_s is not None
        and metrics.p95_time_loss_s is not None
    ):
        mean = metrics.mean_time_loss_s
        p95 = metrics.p95_time_loss_s
    return SeedScore(
        controller=kind,
        scenario=scenario,
        seed=seed,
        mean_time_loss_s=mean,
        p95_time_loss_s=p95,
        throughput=metrics.throughput,
        unfinished=metrics.unfinished,
        teleports=metrics.teleports,
        removed=metrics.removed,
    )


def iter_baseline_rows(
    scenarios: tuple[Scenario, ...],
    seeds: tuple[EvalSeed, ...],
    work_root: Path,
):
    """Yield one row per scenario and controller, scenarios in official order."""

    for spec in scenarios:
        for kind in BASELINE_CONTROLLERS:
            scores = tuple(
                score_episode(
                    kind,
                    spec,
                    seed,
                    work_root / spec.name / kind.value / str(seed.value),
                )
                for seed in seeds
            )
            yield aggregate(scores)
