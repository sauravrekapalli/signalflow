"""The waiting-time reward telescopes. The observation carries the green clock."""

from signalflow.domain import MAX_GREEN_S, Changing, GreenPhase, Serving
from signalflow.observe import GREEN_ELAPSED, OBS_DIM, delay_reward, observation_vector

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
