"""Spread of a metric across demand seeds.

The sample standard deviation uses the n-1 divisor. The interval is a
two-sided 95% Student-t interval on the mean of the per-seed values. The
critical values are tabulated so the number does not depend on SciPy. The
interval is across seeds. It is not a statement about vehicles inside one seed.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from signalflow.domain import ControllerName, SeedScore

# Two-sided 95% points of Student's t with n-1 degrees of freedom, n = len(values).
_T_975 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def spread(values: list[float]) -> tuple[float, float, float, float]:
    """Return mean, sample std, and the 95% CI bounds."""

    n = len(values)
    if n == 0:
        raise ValueError("spread needs at least one value")
    center = statistics.mean(values)
    if n == 1:
        return center, 0.0, center, center
    if n not in _T_975:
        raise ValueError(f"no t critical value for n={n}")
    deviation = statistics.stdev(values)
    half = _T_975[n] * deviation / math.sqrt(n)
    return center, deviation, center - half, center + half


@dataclass(frozen=True, slots=True)
class BaselineRow:
    controller: ControllerName
    scenario_name: str
    n_seeds: int
    n_complete: int
    mean_time_loss_s: float | None
    std_time_loss_s: float | None
    ci95_low_s: float | None
    ci95_high_s: float | None
    mean_p95_time_loss_s: float | None
    std_p95_time_loss_s: float | None
    mean_throughput: float
    std_throughput: float
    unfinished: int
    teleports: int
    removed: int


def aggregate(scores: tuple[SeedScore, ...] | list[SeedScore]) -> BaselineRow:
    """One row. Delay is blank unless every seed finished every trip."""

    if not scores:
        raise ValueError("aggregate needs scores")
    kind = scores[0].controller
    name = scores[0].scenario.name
    for score in scores[1:]:
        if score.controller is not kind or score.scenario.name != name:
            raise ValueError("scores in one row must share a controller and a scenario")
    complete = [score for score in scores if score.mean_time_loss_s is not None]
    mean_delay = std_delay = low = high = mean_p95 = std_p95 = None
    if len(complete) == len(scores):
        means = [float(score.mean_time_loss_s) for score in complete]
        p95s = [float(score.p95_time_loss_s) for score in complete]
        mean_delay, std_delay, low, high = spread(means)
        mean_p95, std_p95, _p95_low, _p95_high = spread(p95s)
    throughputs = [float(score.throughput) for score in scores]
    mean_throughput, std_throughput, _low, _high = spread(throughputs)
    return BaselineRow(
        controller=kind,
        scenario_name=name,
        n_seeds=len(scores),
        n_complete=len(complete),
        mean_time_loss_s=mean_delay,
        std_time_loss_s=std_delay,
        ci95_low_s=low,
        ci95_high_s=high,
        mean_p95_time_loss_s=mean_p95,
        std_p95_time_loss_s=std_p95,
        mean_throughput=mean_throughput,
        std_throughput=std_throughput,
        unfinished=sum(score.unfinished for score in scores),
        teleports=sum(score.teleports for score in scores),
        removed=sum(score.removed for score in scores),
    )
