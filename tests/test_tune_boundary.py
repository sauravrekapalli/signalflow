from pathlib import Path

import pytest

from signalflow.controllers import FixedPlan
from signalflow.domain import ControllerName, DemandName, EvalSeed, NetworkLayout, TrainSeed
from signalflow.evaluate import score_episode
from signalflow.observe import delay_reward
from signalflow.scenarios import scenario, scenario_by_name, short_green_scenarios
from signalflow.tune import TRAIN_TUNE_SEEDS, half_cycle_candidates, select_plan, train_mean_delay
from signalflow.tuned_plans import switching_plans, tuned_plan


def test_tuning_refuses_an_eval_seed_before_sumo_starts(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=30, insert_end_s=5)
    with pytest.raises(TypeError):
        train_mean_delay(FixedPlan(30, 30), spec, (EvalSeed(900_000_000),), tmp_path)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(TypeError):
        select_plan(spec, (FixedPlan(30, 30),), (EvalSeed(900_000_000),), tmp_path)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_evaluation_refuses_a_training_seed_before_sumo_starts(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=30, insert_end_s=5)
    with pytest.raises(TypeError):
        score_episode(
            ControllerName.MAX_PRESSURE,
            spec,
            TrainSeed(0),  # type: ignore[arg-type]
            tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_tune_seeds_stay_in_the_training_range() -> None:
    assert TRAIN_TUNE_SEEDS == (TrainSeed(0), TrainSeed(1), TrainSeed(2))


def test_the_frozen_plans_are_the_search_winners() -> None:
    single = scenario(NetworkLayout.SINGLE, DemandName.BALANCED)
    rush = scenario(NetworkLayout.SINGLE, DemandName.RUSH_EW)
    grid = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED)
    grid_rush = scenario(NetworkLayout.GRID_2X2, DemandName.RUSH_EW)
    assert tuned_plan(single) == FixedPlan(10, 10)
    assert tuned_plan(rush) == FixedPlan(10, 22)
    assert tuned_plan(grid) == FixedPlan(10, 10, ew_offset_s=14, ns_offset_s=14)
    assert tuned_plan(grid_rush) == FixedPlan(10, 14, ew_offset_s=16, ns_offset_s=16)
    big = scenario(NetworkLayout.GRID_3X3, DemandName.BALANCED)
    big_rush = scenario(NetworkLayout.GRID_3X3, DemandName.RUSH_EW)
    assert tuned_plan(big) == FixedPlan(11, 11, ew_offset_s=15, ns_offset_s=15)
    assert tuned_plan(big_rush) == FixedPlan(10, 14, ew_offset_s=16, ns_offset_s=16)


def test_the_second_version_has_its_own_names_and_plans() -> None:
    for spec in short_green_scenarios():
        first = scenario(spec.layout, spec.demand)
        assert spec.name == f"{first.name}-green7"
        assert scenario_by_name(spec.name) == spec
        assert scenario_by_name(first.name) == first
        if spec.demand is DemandName.SHIFTING:
            plans = [plan for _start_s, plan in switching_plans(spec)]
        else:
            plans = [tuned_plan(spec)]
        greens = {green for plan in plans for green in plan.timing_for("B1")[:2]}
        assert min(greens) == (10 if spec.demand is DemandName.BALANCED else 7)


@pytest.mark.parametrize("layout", [NetworkLayout.GRID_2X2, NetworkLayout.GRID_3X3])
@pytest.mark.parametrize("demand", [DemandName.BALANCED, DemandName.RUSH_EW, DemandName.SHIFTING])
def test_the_grid_search_can_reach_its_frozen_plan(
    layout: NetworkLayout, demand: DemandName
) -> None:
    candidates = half_cycle_candidates(demand)
    assert tuned_plan(scenario(layout, demand)) in candidates
    for plan in candidates:
        assert plan.ew_offset_s == plan.ns_offset_s == plan.cycle_s // 2


def test_delay_reward_is_the_drop_in_waiting_time() -> None:
    assert delay_reward(10.0, 15.0) == -5.0
    assert delay_reward(15.0, 10.0) == 5.0
