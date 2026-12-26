"""Fixed plans selected on train seeds 0, 1, and 2.

``python -m signalflow.tune`` searches greens and, on a grid, half-cycle offsets. The
test run does not search, and that command has no held-out seed to pass.
The objective is the mean of the per-seed mean ``timeLoss``. A plan that
leaves a vehicle unfinished scores as infinity. Ties would prefer a more
even split, then a smaller absolute offset.

Train means, seconds, seeds 0, 1, 2:

- single-balanced, 10/10: 7.506 (7.514, 7.532, 7.474). The 30/30 program
  scored 13.339. Shorter cycles kept winning down to the 10 s minimum.
- single-rush, 10/22: 7.613 (7.579, 7.414, 7.845). The 30/30 program
  scored 16.585. Neighbors 21 s and 23 s of east-west green were worse.
- 2x2 balanced, 10/10 with offset 14 on both axes: 7.660 (7.641, 7.696, 7.642).
  The 30/30 program scored 20.025.
- 2x2 rush, 10/14 with offset 16 on both axes: 9.714 (9.735, 9.687, 9.719).
  The 30/30 program scored 27.377.
- 3x3 balanced, 11/11 with offset 15 on both axes: 7.864 (7.826, 7.969, 7.795).
  The 30/30 program scored 50.162.
- 3x3 rush, 10/14 with offset 16 on both axes: 11.043 (11.042, 11.191, 10.896).
  10/30 with north-south offset 17 scored 25.217.
- 2x2 shifting, one plan all hour, 11/11 with offset 15 on both axes: 12.648
  (12.402, 13.149, 12.394). Switching to each period's own plan scored 8.930.
- 3x3 shifting, 11/11 with offset 15 on both axes: 12.663 (12.378, 12.272,
  13.339). Switching scored 10.131.

Grid searches score splits and offsets together. An earlier 2x2 search picked
the split at offset 0 first. It froze 30/30 and 10/30 with north-south offset
17 (20.025 and 12.830), because it never tried a short cycle with a half-cycle
offset.

The plans for greens from 7 s have a split and an offset for every junction. They
come from a separate random search on train seeds 0 to 19, not from
``signalflow.tune``. Means on validation seeds 100 to 109, balanced, rush and
shifting: 7.720, 7.179 and 7.338 on the 2x2, 7.477, 7.558 and 7.592 on the 3x3.
"""

from __future__ import annotations

from signalflow.controllers import FixedPlan, GridPlan
from signalflow.domain import SHORT_MIN_GREEN_S, DemandName, NetworkLayout, Scenario
from signalflow.scenarios import demand_periods

TUNED: dict[tuple[NetworkLayout, DemandName], FixedPlan] = {
    (NetworkLayout.SINGLE, DemandName.BALANCED): FixedPlan(10, 10),
    (NetworkLayout.SINGLE, DemandName.RUSH_EW): FixedPlan(10, 22),
    (NetworkLayout.GRID_2X2, DemandName.BALANCED): FixedPlan(
        10, 10, ew_offset_s=14, ns_offset_s=14
    ),
    (NetworkLayout.GRID_2X2, DemandName.RUSH_EW): FixedPlan(10, 14, ew_offset_s=16, ns_offset_s=16),
    (NetworkLayout.GRID_3X3, DemandName.BALANCED): FixedPlan(
        11, 11, ew_offset_s=15, ns_offset_s=15
    ),
    (NetworkLayout.GRID_3X3, DemandName.RUSH_EW): FixedPlan(10, 14, ew_offset_s=16, ns_offset_s=16),
    (NetworkLayout.GRID_2X2, DemandName.SHIFTING): FixedPlan(
        11, 11, ew_offset_s=15, ns_offset_s=15
    ),
    (NetworkLayout.GRID_3X3, DemandName.SHIFTING): FixedPlan(
        11, 11, ew_offset_s=15, ns_offset_s=15
    ),
}

TUNED_SHORT_GREEN: dict[tuple[NetworkLayout, DemandName], FixedPlan | GridPlan] = {
    # Balanced demand on the 2x2 does not use the shorter minimum.
    (NetworkLayout.GRID_2X2, DemandName.BALANCED): TUNED[
        (NetworkLayout.GRID_2X2, DemandName.BALANCED)
    ],
    (NetworkLayout.GRID_2X2, DemandName.RUSH_EW): GridPlan(32, (7,) * 4, (0, 16, 16, 0)),
    (NetworkLayout.GRID_3X3, DemandName.BALANCED): GridPlan(
        29, (10, 8, 10, 12, 10, 12, 10, 8, 10), (0, 13, 0, 15, 28, 15, 0, 13, 0)
    ),
    (NetworkLayout.GRID_3X3, DemandName.RUSH_EW): GridPlan(
        29, (7,) * 9, (0, 15, 0, 14, 0, 14, 0, 15, 0)
    ),
}

SWITCHING_SHORT_GREEN: dict[NetworkLayout, tuple[tuple[int, FixedPlan | GridPlan], ...]] = {
    NetworkLayout.GRID_2X2: (
        (0, TUNED_SHORT_GREEN[(NetworkLayout.GRID_2X2, DemandName.RUSH_EW)]),
        (1100, TUNED_SHORT_GREEN[(NetworkLayout.GRID_2X2, DemandName.BALANCED)]),
        (2200, GridPlan(32, (17,) * 4, (0, 16, 16, 0))),
    ),
    # The search also placed the switches, 30 s and 10 s after demand changes.
    NetworkLayout.GRID_3X3: (
        (0, GridPlan(29, (7,) * 9, (25, 10, 25, 10, 24, 10, 25, 10, 25))),
        (
            1130,
            GridPlan(29, (10, 8, 10, 12, 10, 12, 10, 8, 10), (27, 11, 27, 13, 26, 13, 27, 11, 27)),
        ),
        (2210, GridPlan(29, (14,) * 9, (0, 14, 0, 15, 0, 15, 0, 14, 0))),
    ),
}


def switching_plans(scenario: Scenario) -> tuple[tuple[int, FixedPlan | GridPlan], ...]:
    """The plan tuned for each stretch of demand, with its start time.

    North-south rush is east-west rush turned by 90 degrees, and so is its plan.
    """

    if scenario.min_green_s == SHORT_MIN_GREEN_S:
        return SWITCHING_SHORT_GREEN[scenario.layout]
    plans = []
    periods = demand_periods(scenario.demand, scenario.insert_end_s)
    for start_s, _end_s, demand in periods:
        if demand is DemandName.RUSH_NS:
            rush = TUNED[(scenario.layout, DemandName.RUSH_EW)]
            plan = FixedPlan(rush.ew_green_s, rush.ns_green_s, rush.ns_offset_s, rush.ew_offset_s)
        else:
            plan = TUNED[(scenario.layout, demand)]
        plans.append((start_s, plan))
    return tuple(plans)


def tuned_plan(scenario: Scenario) -> FixedPlan | GridPlan:
    key = (scenario.layout, scenario.demand)
    try:
        return (TUNED_SHORT_GREEN if scenario.min_green_s == SHORT_MIN_GREEN_S else TUNED)[key]
    except KeyError as exc:
        raise KeyError(scenario.name) from exc
