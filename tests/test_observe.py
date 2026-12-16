"""The waiting-time reward telescopes. Discounting is what keeps it informative."""

from signalflow.observe import delay_reward


def test_delay_reward_telescopes() -> None:
    waiting = [0.0, 5.0, 4.0, 9.0, 1.0]
    pairs = zip(waiting, waiting[1:], strict=False)
    total = sum(delay_reward(before, after) for before, after in pairs)
    assert total == -(waiting[-1] - waiting[0])
