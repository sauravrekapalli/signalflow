"""Phase length has to be able to follow the demand.

A policy that only reads the phase bit requests the other green on every
decision. With a 5 s decision and a 10 s minimum, that is a 10/10 cycle on
every demand. The Milestone 3 balanced checkpoints were that policy.

A policy that can read approach density and how long the green has already
run holds the heavier approach and releases the lighter one at the minimum.
Rush east-west then stays green longer than north-south. Balanced demand
does not open that gap. The elapsed feature is load-bearing: if it stays 0,
this policy never releases and both greens run to the maximum.
"""

from __future__ import annotations

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    DemandName,
    GreenPhase,
    NetworkLayout,
    Serving,
    TrainSeed,
)
from signalflow.env import SignalEnv
from signalflow.observe import DENSITY_START, GREEN_ELAPSED, PHASE_NS
from signalflow.scenarios import scenario

_DECISION_S = 5
_HOLD_S = 35
_HORIZON_S = 600
_INSERT_END_S = 480
_SEED = TrainSeed(0)


def _phase_only(observation: object) -> int:
    """Request the green that is not showing. Ignores queues and the clock."""

    vector = observation  # type: ignore[assignment]
    return 1 if float(vector[PHASE_NS]) > 0.5 else 0


def _follow_demand(observation: object) -> int:
    """Hold the heavier approach. Release the other one at min green.

    The switch has to be requested on the decision that starts about 5 s
    before the target, because that action is held until the next decision
    and a legal switch fires at the start of the window.
    """

    vector = observation  # type: ignore[assignment]
    elapsed_s = float(vector[GREEN_ELAPSED]) * MAX_GREEN_S
    # Density, not the halted queue. A queue disappears once the green starts,
    # so a queue comparison releases the heavy approach after a few seconds.
    # Cars still on the approach keep the density up for the rest of the green.
    ns_load = float(vector[DENSITY_START] + vector[DENSITY_START + 3])
    ew_load = float(vector[DENSITY_START + 1] + vector[DENSITY_START + 2])
    phase_ns = float(vector[PHASE_NS]) > 0.5
    if phase_ns:
        limit = _HOLD_S if ns_load > ew_load else MIN_GREEN_S
        return 0 if elapsed_s < limit - _DECISION_S else 1
    limit = _HOLD_S if ew_load > ns_load else MIN_GREEN_S
    return 1 if elapsed_s < limit - _DECISION_S else 0


def _green_lengths(demand: DemandName, policy) -> tuple[list[int], list[int]]:
    spec = scenario(
        NetworkLayout.SINGLE,
        demand,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    env = SignalEnv(spec, decision_interval_s=_DECISION_S, control=True)
    ns: list[int] = []
    ew: list[int] = []
    current: GreenPhase | None = None
    length = 0
    try:
        env.reset(options={"demand_seed": _SEED})
        while env._time < spec.horizon_s:
            action = policy(env._observe())
            requested = GreenPhase.NS if action == 0 else GreenPhase.EW
            for _ in range(_DECISION_S):
                if env._time >= spec.horizon_s:
                    break
                phase = env._state.phase if isinstance(env._state, Serving) else None
                if phase != current:
                    if current is GreenPhase.NS and length:
                        ns.append(length)
                    elif current is GreenPhase.EW and length:
                        ew.append(length)
                    current = phase
                    length = 0
                if phase is not None:
                    length += 1
                env._one_second(requested)
    finally:
        env.close()
    return ns, ew


def _mean(values: list[int]) -> float:
    assert values
    return sum(values) / len(values)


def test_phase_only_policy_is_min_green_on_both_demands() -> None:
    for demand in (DemandName.BALANCED, DemandName.RUSH_EW):
        ns, ew = _green_lengths(demand, _phase_only)
        assert ns == [MIN_GREEN_S] * len(ns)
        assert ew == [MIN_GREEN_S] * len(ew)


def test_phase_duration_follows_demand() -> None:
    balanced_ns, balanced_ew = _green_lengths(DemandName.BALANCED, _follow_demand)
    rush_ns, rush_ew = _green_lengths(DemandName.RUSH_EW, _follow_demand)
    balanced_gap = abs(_mean(balanced_ew) - _mean(balanced_ns))
    rush_gap = _mean(rush_ew) - _mean(rush_ns)
    # Measured on train seed 0, 600 s: rush gap about 8 s, balanced gap about 2 s.
    assert rush_gap > 5
    assert balanced_gap < 4
    assert rush_gap > balanced_gap + 4
    assert _mean(rush_ns) < 15
