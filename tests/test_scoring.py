import math

from signalflow.domain import (
    ControllerName,
    DemandName,
    EvalSeed,
    NetworkLayout,
    Scenario,
    SeedScore,
)
from signalflow.scoring import aggregate, spread


def _scenario() -> Scenario:
    return Scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=10, insert_end_s=5)


def _score(**overrides: object) -> SeedScore:
    values: dict[str, object] = {
        "controller": ControllerName.MAX_PRESSURE,
        "scenario": _scenario(),
        "seed": EvalSeed(900_000_000),
        "mean_time_loss_s": 10.0,
        "p95_time_loss_s": 20.0,
        "throughput": 5,
        "unfinished": 0,
        "teleports": 0,
        "removed": 0,
    }
    values.update(overrides)
    return SeedScore(**values)  # type: ignore[arg-type]


def test_spread_uses_sample_std_and_student_t() -> None:
    center, deviation, low, high = spread([10.0, 20.0, 30.0])
    assert center == 20.0
    assert deviation == 10.0
    half = 4.303 * 10.0 / math.sqrt(3)
    assert round(low, 5) == round(20.0 - half, 5)
    assert round(high, 5) == round(20.0 + half, 5)


def test_an_incomplete_seed_blanks_the_delay() -> None:
    finished = _score(seed=EvalSeed(900_000_000), mean_time_loss_s=10.0, throughput=4)
    stuck = _score(
        seed=EvalSeed(900_000_001),
        mean_time_loss_s=None,
        p95_time_loss_s=None,
        throughput=1,
        unfinished=3,
    )
    row = aggregate((finished, stuck))
    assert row.mean_time_loss_s is None
    assert row.ci95_low_s is None
    assert row.n_complete == 1
    assert row.unfinished == 3
    assert row.mean_throughput == 2.5


def test_delay_is_not_recorded_for_an_unfinished_episode() -> None:
    import pytest

    with pytest.raises(ValueError):
        _score(mean_time_loss_s=10.0, unfinished=1)
