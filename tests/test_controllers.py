from pathlib import Path

import pytest

from signalflow.control import signal_trace
from signalflow.controllers import (
    FixedPlan,
    FixedPlanController,
    GridPlan,
    MaxPressureController,
    RandomController,
    SwitchingPlanController,
    choose_phase,
)
from signalflow.domain import (
    SHORT_MIN_GREEN_S,
    DemandName,
    GreenPhase,
    NetworkLayout,
    TrainSeed,
)
from signalflow.junctions import approach_lanes, through_movements
from signalflow.scenarios import build_network, scenario
from signalflow.signals import NS_GREEN, NS_YELLOW, schedule
from signalflow.tuned_plans import switching_plans

_NS = GreenPhase.NS
_EW = GreenPhase.EW


def test_max_pressure_keeps_the_current_phase_on_a_tie() -> None:
    tied = {_NS: 4, _EW: 4}
    assert choose_phase(_NS, tied) is _NS
    assert choose_phase(_EW, tied) is _EW
    assert choose_phase(_NS, {_NS: 1, _EW: 2}) is _EW
    assert choose_phase(_EW, {_NS: 5, _EW: 3}) is _NS


def test_random_requests_follow_the_seed() -> None:
    from signalflow.domain import Serving

    state = Serving(_NS, 0)
    first = RandomController(TrainSeed(1))
    second = RandomController(TrainSeed(1))
    other = RandomController(TrainSeed(2))
    drawn = [first.request(t, "A0", state, {}) for t in range(30)]
    assert drawn == [second.request(t, "A0", state, {}) for t in range(30)]
    assert drawn != [other.request(t, "A0", state, {}) for t in range(30)]


def test_random_rejects_a_raw_int() -> None:
    import pytest

    with pytest.raises(TypeError):
        RandomController(1)  # type: ignore[arg-type]


def test_offsets_are_one_per_axis() -> None:
    plan = FixedPlan(30, 30, ew_offset_s=-13, ns_offset_s=14)
    assert plan.offset_for("A0") == 0
    assert plan.offset_for("B0") == -13
    assert plan.offset_for("A1") == 14
    assert plan.offset_for("B1") == 1
    # Column and row scale on a larger grid.
    assert plan.offset_for("C2") == 2 * (-13) + 2 * 14


def test_through_movements_are_two_per_phase(tmp_path: Path) -> None:
    for layout, count in (
        (NetworkLayout.SINGLE, 1),
        (NetworkLayout.GRID_2X2, 4),
        (NetworkLayout.GRID_3X3, 9),
    ):
        net = build_network(layout, tmp_path / layout.value / "net.xml")
        movements = through_movements(net)
        assert len(movements) == count
        for tls_id, phases in movements.items():
            assert set(phases) == {_NS, _EW}
            lanes = approach_lanes(net, tls_id)
            assert len(lanes) == 4
            for _phase, moves in phases.items():
                assert len(moves) == 2
                assert len({move.incoming for move in moves}) == 2


def test_the_runner_shows_the_schedule_including_yellow(tmp_path: Path) -> None:
    plan = FixedPlan(10, 10)
    shown = signal_trace(
        FixedPlanController(plan),
        NetworkLayout.SINGLE,
        plan.cycle_s,
        tmp_path / "single",
    )
    assert shown["A0"] == schedule(10, 10, 0, plan.cycle_s)


def test_grid_offsets_show_up_on_the_live_signals(tmp_path: Path) -> None:
    plan = FixedPlan(10, 12, ew_offset_s=-13, ns_offset_s=14)
    seconds = 40
    shown = signal_trace(
        FixedPlanController(plan),
        NetworkLayout.GRID_2X2,
        seconds,
        tmp_path / "grid",
    )
    for tls_id in ("A0", "A1", "B0", "B1"):
        assert shown[tls_id] == schedule(10, 12, plan.offset_for(tls_id), seconds)


def test_a_grid_plan_times_every_junction_on_its_own(tmp_path: Path) -> None:
    plan = GridPlan(32, (7, 8, 17, 12), (0, 16, 5, 20))
    seconds = 70
    shown = signal_trace(
        FixedPlanController(plan),
        NetworkLayout.GRID_2X2,
        seconds,
        tmp_path / "grid",
        min_green_s=SHORT_MIN_GREEN_S,
    )
    assert shown["A0"][:8] == (NS_GREEN,) * 7 + (NS_YELLOW,)
    timings = {"A0": (7, 17, 0), "A1": (8, 16, 16), "B0": (17, 7, 5), "B1": (12, 12, 20)}
    for tls_id, (ns_green_s, ew_green_s, offset_s) in timings.items():
        assert shown[tls_id] == schedule(ns_green_s, ew_green_s, offset_s, seconds)


def test_a_grid_plan_needs_legal_greens_and_a_square_grid() -> None:
    with pytest.raises(ValueError):
        GridPlan(32, (6, 7, 7, 7), (0, 0, 0, 0))
    with pytest.raises(ValueError):
        GridPlan(32, (7, 7, 7, 18), (0, 0, 0, 0))
    with pytest.raises(ValueError):
        GridPlan(32, (7, 7, 7), (0, 0, 0))
    with pytest.raises(ValueError):
        GridPlan(32, (7, 7, 7, 7), (0, 0, 0, 0)).timing_for("C0")


def test_max_pressure_starts_on_north_south() -> None:
    controller = MaxPressureController()
    assert controller.initial_state("A0").phase is _NS
    assert controller.name.value == "max_pressure"


def test_switching_plans_follow_the_clock_and_turn_with_the_rush() -> None:
    plans = switching_plans(scenario(NetworkLayout.GRID_2X2, DemandName.SHIFTING))
    assert [start_s for start_s, _plan in plans] == [0, 1100, 2200]
    first, middle, last = (plan for _start_s, plan in plans)
    assert (last.ns_green_s, last.ew_green_s) == (first.ew_green_s, first.ns_green_s)

    controller = SwitchingPlanController(plans)
    state = controller.initial_state("A0")
    assert state == FixedPlanController(first).initial_state("A0")
    for time_s, plan in ((1099, first), (1100, middle), (2200, last)):
        expected = FixedPlanController(plan).request(time_s, "B1", state, {})
        assert controller.request(time_s, "B1", state, {}) == expected
    with pytest.raises(ValueError):
        SwitchingPlanController(plans[1:])
