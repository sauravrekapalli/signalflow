from pathlib import Path

import pytest

from signalflow.domain import (
    EVAL_SEED_START,
    TRAIN_SEED_STOP,
    ControllerName,
    DemandName,
    EpisodeResult,
    EvalSeed,
    IncompleteEpisode,
    NetworkLayout,
    Scenario,
    TrainSeed,
)
from signalflow.runner import config_hash, evaluate_fixed_time, git_commit
from signalflow.scenarios import official_scenarios, scenario


def test_train_and_eval_seeds_are_disjoint() -> None:
    assert TrainSeed(0).value == 0
    assert TrainSeed(TRAIN_SEED_STOP - 1).value == TRAIN_SEED_STOP - 1
    assert EvalSeed(EVAL_SEED_START).value == EVAL_SEED_START
    assert EvalSeed(10**12).value == 10**12
    with pytest.raises(ValueError):
        TrainSeed(-1)
    with pytest.raises(ValueError):
        TrainSeed(TRAIN_SEED_STOP)
    with pytest.raises(ValueError):
        EvalSeed(EVAL_SEED_START - 1)
    with pytest.raises(TypeError):
        TrainSeed(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EvalSeed(1.0)  # type: ignore[arg-type]


def test_scenario_rejects_demand_past_the_horizon() -> None:
    with pytest.raises(ValueError):
        Scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=10, insert_end_s=11)
    with pytest.raises(ValueError):
        Scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=0, insert_end_s=0)
    with pytest.raises(TypeError):
        Scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=True, insert_end_s=0)  # type: ignore[arg-type]


def test_episode_result_requires_a_complete_eval_run() -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=10, insert_end_s=5)
    seed = EvalSeed(EVAL_SEED_START)
    EpisodeResult(
        controller=ControllerName.FIXED_TIME,
        scenario=spec,
        seed=seed,
        mean_time_loss_s=1.0,
        p95_time_loss_s=2.0,
        throughput=3,
        unfinished=0,
        teleports=0,
        removed=0,
        config_hash="abc",
        git_commit="unknown",
    )
    with pytest.raises(IncompleteEpisode):
        EpisodeResult(
            controller=ControllerName.FIXED_TIME,
            scenario=spec,
            seed=seed,
            mean_time_loss_s=1.0,
            p95_time_loss_s=2.0,
            throughput=3,
            unfinished=1,
            teleports=0,
            removed=0,
            config_hash="abc",
            git_commit="unknown",
        )
    with pytest.raises(TypeError):
        EpisodeResult(
            controller=ControllerName.FIXED_TIME,
            scenario=spec,
            seed=TrainSeed(1),  # type: ignore[arg-type]
            mean_time_loss_s=1.0,
            p95_time_loss_s=2.0,
            throughput=3,
            unfinished=0,
            teleports=0,
            removed=0,
            config_hash="abc",
            git_commit="unknown",
        )


def test_evaluation_refuses_a_training_seed_before_sumo_starts(tmp_path: Path) -> None:
    work = tmp_path / "eval"
    with pytest.raises(TypeError):
        evaluate_fixed_time(official_scenarios()[0], TrainSeed(1), work)  # type: ignore[arg-type]
    assert not work.exists()
    with pytest.raises(TypeError):
        evaluate_fixed_time(official_scenarios()[0], 900_000_000, work)  # type: ignore[arg-type]
    assert not work.exists()


def test_config_hash_depends_on_the_seed_and_not_on_the_commit() -> None:
    spec = official_scenarios()[0]
    first = EvalSeed(EVAL_SEED_START)
    second = EvalSeed(EVAL_SEED_START + 1)
    assert config_hash(spec, first) == config_hash(spec, first)
    assert config_hash(spec, first) != config_hash(spec, second)
    assert git_commit()
