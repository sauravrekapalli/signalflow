"""The harness refuses the wrong seed split before it writes a network."""

from pathlib import Path

import numpy as np
import pytest

from signalflow.domain import ControllerName, DemandName, EvalSeed, NetworkLayout, TrainSeed
from signalflow.env import resolve_demand
from signalflow.harness import evaluate_controller, train_seed_mean_delay
from signalflow.scenarios import scenario, scenario_by_name
from signalflow.train import train_scenario


def test_evaluation_refuses_a_train_seed_before_any_file(tmp_path: Path) -> None:
    work = tmp_path / "absent"
    with pytest.raises(TypeError, match="EvalSeed"):
        evaluate_controller(
            ControllerName.FIXED_TIME,
            scenario_by_name("single-balanced"),
            (TrainSeed(1),),  # type: ignore[arg-type]
            work,
        )
    assert not work.exists()


def test_train_diagnosis_refuses_an_eval_seed(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="TrainSeed"):
        train_seed_mean_delay(
            tmp_path / "missing.zip",
            scenario_by_name("single-balanced"),
            (EvalSeed(900_000_000),),
            tmp_path / "work",
            decision_interval_s=5,
        )
    assert not (tmp_path / "work").exists()
    assert not (tmp_path / "missing.zip").exists()


def test_ppo_training_refuses_the_grid(tmp_path: Path) -> None:
    grid = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED)
    with pytest.raises(ValueError, match="one intersection"):
        train_scenario(grid, tmp_path)


def test_resolve_demand_pins_an_explicit_seed_and_draws_from_the_pool() -> None:
    pool = (TrainSeed(3), TrainSeed(4), TrainSeed(5))
    generator = np.random.default_rng(7)
    drawn = [resolve_demand(None, pool, generator) for _ in range(12)]
    again = np.random.default_rng(7)
    assert drawn == [resolve_demand(None, pool, again) for _ in range(12)]
    assert all(item in pool for item in drawn)
    pinned = resolve_demand({"demand_seed": EvalSeed(900_000_000)}, pool, generator)
    assert type(pinned) is EvalSeed
    assert pinned.value == 900_000_000
    with pytest.raises(TypeError):
        resolve_demand({"demand_seed": 3}, pool, generator)
