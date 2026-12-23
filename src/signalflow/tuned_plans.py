"""Fixed plans selected on train seeds 0, 1, and 2.

``python -m signalflow.tune`` searches greens and, on the grid, offsets. The
test run does not search, and that command has no held-out seed to pass.
The objective is the mean of the per-seed mean ``timeLoss``. A plan that
leaves a vehicle unfinished scores as infinity. Ties would prefer a more
even split, then a smaller absolute offset. These four plans won.

Train means, seconds, seeds 0, 1, 2:

- single-balanced, 10/10: 7.506 (7.514, 7.532, 7.474). The 30/30 program
  scored 13.339. Shorter cycles kept winning down to the 10 s minimum.
- single-rush, 10/22: 7.613 (7.579, 7.414, 7.845). The 30/30 program
  scored 16.585. Neighbors 21 s and 23 s of east-west green were worse.
- grid balanced, 30/30 with offset 0: 20.025 (20.607, 19.474, 19.993).
  Every travel-time and half-cycle offset was worse, by about 3 s.
- grid rush, 10/30 with north-south offset 17: 12.830 (12.934, 12.745, 12.811).
  The same split at offset 0 scored 16.940. The 30/30 program scored 27.377.
  East-west offset 0 beat a 13 s or 14 s shift. Offset 17 beat 16 and 18.
"""

from __future__ import annotations

from signalflow.controllers import FixedPlan
from signalflow.domain import DemandName, NetworkLayout, Scenario

TUNED: dict[tuple[NetworkLayout, DemandName], FixedPlan] = {
    (NetworkLayout.SINGLE, DemandName.BALANCED): FixedPlan(10, 10),
    (NetworkLayout.SINGLE, DemandName.RUSH_EW): FixedPlan(10, 22),
    (NetworkLayout.GRID_2X2, DemandName.BALANCED): FixedPlan(30, 30),
    (NetworkLayout.GRID_2X2, DemandName.RUSH_EW): FixedPlan(10, 30, ew_offset_s=0, ns_offset_s=17),
    # Provisional: same splits as the 2x2 winners until a dedicated 3x3 tune.
    (NetworkLayout.GRID_3X3, DemandName.BALANCED): FixedPlan(30, 30),
    (NetworkLayout.GRID_3X3, DemandName.RUSH_EW): FixedPlan(10, 30, ew_offset_s=0, ns_offset_s=17),
}


def tuned_plan(scenario: Scenario) -> FixedPlan:
    key = (scenario.layout, scenario.demand)
    try:
        return TUNED[key]
    except KeyError as exc:
        raise KeyError(scenario.name) from exc
