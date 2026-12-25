import random

import pytest

from signalflow.approach_lights import (
    GREENS,
    RoadGreen,
    RoadLight,
    advance,
    allowed,
    phase_string,
)
from signalflow.domain import MAX_GREEN_S, MIN_GREEN_S, YELLOW_S, Changing, GreenPhase, Serving
from signalflow.signals import advance as advance_axis
from signalflow.signals import phase_string as axis_string

_NS, _EW = RoadGreen.NORTH_SOUTH, RoadGreen.EAST_WEST


def _show(light: RoadLight, request: RoadGreen, seconds: int) -> tuple[RoadLight, list[str]]:
    shown = []
    for _ in range(seconds):
        shown.append(phase_string(light))
        light = advance(light, request)
    return light, shown


def test_two_greens_show_the_same_lights_as_the_axis_signals() -> None:
    rng = random.Random(0)
    ours, theirs = RoadLight(), Serving(GreenPhase.NS, 0)
    want = _NS
    for _ in range(5000):
        assert phase_string(ours) == axis_string(theirs)
        if rng.random() < 0.1:
            want = _EW if want is _NS else _NS
        ours = advance(ours, want)
        theirs = advance_axis(theirs, GreenPhase.NS if want is _NS else GreenPhase.EW)


def test_ending_one_road_early_frees_the_left_turn_facing_it() -> None:
    light, _ = _show(RoadLight(), _NS, MIN_GREEN_S)
    light, shown = _show(light, RoadGreen.SOUTHBOUND, 1 + YELLOW_S + 1)
    assert shown == ["GGgrrrGGgrrr"] + ["GGgrrryyyrrr"] * YELLOW_S + ["GGGrrrrrrrrr"]
    assert light.green_s[0] == MIN_GREEN_S + 1 + YELLOW_S + 1


def test_the_other_road_joins_without_a_yellow() -> None:
    light, _ = _show(RoadLight(RoadGreen.EASTBOUND), RoadGreen.EASTBOUND, 3)
    _, shown = _show(light, _EW, 2)
    assert shown == ["rrrrrrrrrGGG", "rrrGGgrrrGGg"]


def test_a_road_that_just_started_holds_the_light_for_its_minimum() -> None:
    light, _ = _show(RoadLight(RoadGreen.EASTBOUND), RoadGreen.EASTBOUND, 30)
    light = advance(light, _EW)
    assert RoadGreen.WESTBOUND in allowed(light)
    assert _NS not in allowed(light)
    light, _ = _show(light, _EW, MIN_GREEN_S - 1)
    assert _NS in allowed(light)


@pytest.mark.parametrize("seed", range(3))
def test_any_requests_keep_the_limits_and_never_skip_a_yellow(seed: int) -> None:
    rng = random.Random(seed)
    light, want, before = RoadLight(), _NS, "GGgrrrGGgrrr"
    green_s = [0] * 4
    for second in range(20000):
        text = phase_string(light)
        for road in range(4):
            was, now = before[3 * road], text[3 * road]
            assert was + now not in ("Gr", "ry", "yG")
            if was + now == "Gy":
                assert MIN_GREEN_S <= green_s[road] <= MAX_GREEN_S or second < MIN_GREEN_S
            green_s[road] = green_s[road] + 1 if now == "G" else 0
        served = {road % 2 for road in range(4) if text[3 * road] != "r"}
        assert len(served) == 1
        before = text
        if rng.random() < 0.2:
            want = rng.choice(GREENS)
        light = advance(light, want)


def test_a_changing_axis_signal_has_a_counterpart() -> None:
    light = RoadLight(_NS, _EW, YELLOW_S)
    assert phase_string(light) == axis_string(Changing(GreenPhase.NS, GreenPhase.EW, YELLOW_S))
    assert allowed(light) == ()
    with pytest.raises(ValueError):
        RoadLight(_NS, _EW, 0)
