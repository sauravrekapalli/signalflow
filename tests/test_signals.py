import pytest

from signalflow.controllers import FixedPlan
from signalflow.domain import (
    MAX_GREEN_S,
    SHORT_MIN_GREEN_S,
    YELLOW_S,
    Changing,
    GreenPhase,
    Serving,
)
from signalflow.signals import (
    EW_GREEN,
    EW_YELLOW,
    NS_GREEN,
    NS_YELLOW,
    advance,
    schedule,
)

_NS = GreenPhase.NS
_EW = GreenPhase.EW


def test_equal_split_is_green_then_yellow_then_the_other_green() -> None:
    shown = schedule(30, 30, 0, 68)
    assert shown == (NS_GREEN,) * 30 + (NS_YELLOW,) * 4 + (EW_GREEN,) * 30 + (EW_YELLOW,) * 4


def test_unequal_split_keeps_each_green_for_its_own_duration() -> None:
    shown = schedule(20, 40, 0, 68)
    assert shown[:20] == (NS_GREEN,) * 20
    assert shown[20:24] == (NS_YELLOW,) * 4
    assert shown[24:64] == (EW_GREEN,) * 40
    assert shown[64:] == (EW_YELLOW,) * 4


def test_negative_offset_rotates_the_cycle() -> None:
    base = schedule(30, 30, 0, 68)
    shifted = schedule(30, 30, -13, 68)
    assert shifted == base[55:] + base[:55]


def test_two_different_greens_are_never_adjacent() -> None:
    shown = schedule(15, 45, -14, 200)
    greens = {NS_GREEN, EW_GREEN}
    for left, right in zip(shown, shown[1:], strict=False):
        if left in greens and right in greens:
            assert left == right


def test_min_green_blocks_an_early_switch() -> None:
    state = Serving(_NS, 0)
    for _ in range(9):
        state = advance(state, _EW)
        assert isinstance(state, Serving)
        assert state.phase is _NS
    assert advance(state, _EW) == Changing(_NS, _EW, YELLOW_S)


def test_the_shorter_minimum_opens_the_switch_after_seven_seconds() -> None:
    state = Serving(_NS, 0)
    for _ in range(6):
        state = advance(state, _EW, SHORT_MIN_GREEN_S)
        assert isinstance(state, Serving)
    assert advance(state, _EW, SHORT_MIN_GREEN_S) == Changing(_NS, _EW, YELLOW_S)


def test_yellow_runs_to_its_destination_when_the_request_flips() -> None:
    state = Changing(_NS, _EW, YELLOW_S)
    for _ in range(YELLOW_S - 1):
        state = advance(state, _NS)
        assert isinstance(state, Changing)
        assert state.destination is _EW
    assert advance(state, _NS) == Serving(_EW, 0)


def test_max_green_leaves_even_if_the_request_stays() -> None:
    assert advance(Serving(_NS, MAX_GREEN_S - 1), _NS) == Changing(_NS, _EW, YELLOW_S)


def test_serving_rejects_an_elapsed_at_the_maximum() -> None:
    with pytest.raises(ValueError):
        Serving(_NS, MAX_GREEN_S)


def test_changing_rejects_a_yellow_to_the_same_phase() -> None:
    with pytest.raises(ValueError):
        Changing(_NS, _NS, YELLOW_S)


def test_a_green_shorter_than_the_minimum_cannot_be_a_plan() -> None:
    with pytest.raises(ValueError):
        FixedPlan(9, 30)
