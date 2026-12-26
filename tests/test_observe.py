"""The waiting-time reward telescopes. The observation carries the green clock."""

import pytest

from signalflow.domain import MAX_GREEN_S, MIN_GREEN_S, Changing, GreenPhase, Serving
from signalflow.observe import (
    CELL_M,
    GREEN_ELAPSED,
    MIN_GREEN,
    N_CELLS,
    OBS_DIM,
    cell_occupancy,
    delay_reward,
    observation_vector,
    occupancy,
    slowness,
    time_loss_reward,
    time_loss_seconds,
)

_EMPTY = (0.0, 0.0, 0.0, 0.0)


def test_delay_reward_telescopes() -> None:
    waiting = [0.0, 5.0, 4.0, 9.0, 1.0]
    pairs = zip(waiting, waiting[1:], strict=False)
    total = sum(delay_reward(before, after) for before, after in pairs)
    assert total == -(waiting[-1] - waiting[0])


def test_green_elapsed_changes_the_observation() -> None:
    start = observation_vector(Serving(GreenPhase.NS, 0), _EMPTY, _EMPTY)
    later = observation_vector(Serving(GreenPhase.NS, 30), _EMPTY, _EMPTY)
    yellow = observation_vector(Changing(GreenPhase.NS, GreenPhase.EW, 4), _EMPTY, _EMPTY)
    assert start.shape == (OBS_DIM,)
    assert start[GREEN_ELAPSED] == 0.0
    assert later[GREEN_ELAPSED] == 30 / MAX_GREEN_S
    assert yellow[GREEN_ELAPSED] == 0.0
    # Elapsed 0 is still inside min green. Elapsed 30 is not. The lanes match.
    assert start[4:GREEN_ELAPSED].tolist() == later[4:GREEN_ELAPSED].tolist()
    assert float(start[0]) == float(later[0]) == 1.0
    assert start.tolist() != later.tolist()


def test_time_loss_counts_slow_movement() -> None:
    assert time_loss_seconds(0.0, 10.0) == 1.0
    assert time_loss_seconds(10.0, 10.0) == 0.0
    assert time_loss_seconds(5.0, 10.0) == 0.5
    assert time_loss_seconds(12.0, 10.0) == 0.0
    assert time_loss_seconds(0.0, 0.0) == 0.0
    assert time_loss_reward(1.5) + time_loss_reward(2.5) == -4.0


def test_the_min_green_flag_uses_the_decision_horizon() -> None:
    # A 5 s action taken at elapsed 5 ends a 10 s green inside that window.
    # A 1 s check still says the switch is illegal. Elapsed 0 cannot switch
    # inside 5 s. Elapsed 4 cannot either: the window displays 4 through 8.
    empty = _EMPTY
    at_five = observation_vector(Serving(GreenPhase.NS, 5), empty, empty, horizon_s=5)
    one_second = observation_vector(Serving(GreenPhase.NS, 5), empty, empty, horizon_s=1)
    at_start = observation_vector(Serving(GreenPhase.NS, 0), empty, empty, horizon_s=5)
    too_early = observation_vector(
        Serving(GreenPhase.NS, MIN_GREEN_S - 6), empty, empty, horizon_s=5
    )
    assert at_five[MIN_GREEN] == 1.0
    assert one_second[MIN_GREEN] == 0.0
    assert at_start[MIN_GREEN] == 0.0
    assert too_early[MIN_GREEN] == 0.0


def test_a_car_moves_smoothly_through_the_cells() -> None:
    car = occupancy(1, CELL_M)
    third = cell_occupancy([2.5 * CELL_M])
    assert third[2] == pytest.approx(car)
    assert third.sum() == pytest.approx(car)
    between = cell_occupancy([2.75 * CELL_M])
    assert between[2:4] == pytest.approx([0.75 * car, 0.25 * car])
    # At the stop line and beyond the last cell a car stays in the end cell.
    assert cell_occupancy([0.0])[0] == pytest.approx(car)
    assert cell_occupancy([2 * N_CELLS * CELL_M])[-1] == pytest.approx(car)
    assert cell_occupancy([]).tolist() == [0.0] * N_CELLS


def test_a_cell_counts_a_car_by_how_slow_it_is() -> None:
    car = occupancy(1, CELL_M)
    assert (slowness(0.0), slowness(CELL_M)) == (1.0, 0.0)
    slow = cell_occupancy([0.5 * CELL_M, 0.5 * CELL_M, 1.5 * CELL_M], [1.0, 0.25, 0.0])
    assert slow[:2] == pytest.approx([1.25 * car, 0.0])
