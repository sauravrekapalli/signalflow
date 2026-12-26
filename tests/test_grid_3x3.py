"""3x3 network geometry, short smokes, and zero-shot 2x2 transfer."""

from pathlib import Path

import pytest

from signalflow.domain import (
    ControllerName,
    DemandName,
    Direction,
    EvalSeed,
    NetworkLayout,
    TrainSeed,
)
from signalflow.evaluate import score_episode
from signalflow.grid_env import GridEnv
from signalflow.harness import evaluate_controller
from signalflow.junctions import compass_approaches, lane_owners, neighbor_map
from signalflow.metrics import summarize
from signalflow.observe import GRID_OBS_DIM, OBS_DIM
from signalflow.ppo_grid import GridPolicy, run_grid_episode, train_grid
from signalflow.scenarios import build_network, junction_ids, scenario, scenario_by_name

# Three hops of 200 m plus junction delay need more clock than the 2x2 smoke.
_HORIZON_S = 420
_INSERT_END_S = 50
_AGENTS_3X3 = junction_ids(NetworkLayout.GRID_3X3)


def test_layout_geometry_is_on_the_enum() -> None:
    assert NetworkLayout.SINGLE.grid_size == (1, 1)
    assert not NetworkLayout.SINGLE.is_grid
    assert NetworkLayout.GRID_2X2.grid_size == (2, 2)
    assert NetworkLayout.GRID_2X2.is_grid
    assert NetworkLayout.GRID_3X3.grid_size == (3, 3)
    assert NetworkLayout.GRID_3X3.is_grid
    assert _AGENTS_3X3 == (
        "A0",
        "A1",
        "A2",
        "B0",
        "B1",
        "B2",
        "C0",
        "C1",
        "C2",
    )
    assert scenario_by_name("grid_3x3-balanced").layout is NetworkLayout.GRID_3X3
    assert scenario_by_name("grid_3x3-rush_ew").demand is DemandName.RUSH_EW


def test_3x3_neighbors_and_lane_owners_partition(tmp_path: Path) -> None:
    net_path = build_network(NetworkLayout.GRID_3X3, tmp_path / "net.xml")
    neighbors = neighbor_map(net_path)
    assert set(neighbors) == set(_AGENTS_3X3)

    def count(tls_id: str) -> int:
        return sum(1 for other in neighbors[tls_id].values() if other is not None)

    # Corners have two neighbors, edge junctions three, interior B1 has four.
    assert count("A0") == 2
    assert count("C2") == 2
    assert count("A1") == 3
    assert count("B0") == 3
    assert count("B1") == 4
    assert neighbors["B1"][Direction.NORTH] == "B2"
    assert neighbors["B1"][Direction.EAST] == "C1"
    assert neighbors["B1"][Direction.SOUTH] == "B0"
    assert neighbors["B1"][Direction.WEST] == "A1"

    for tls_id in _AGENTS_3X3:
        assert len(compass_approaches(net_path, tls_id)) == 4

    owners = lane_owners(net_path)
    assert set(owners.values()) == set(_AGENTS_3X3)
    assert owners["A0B0_0"] == "B0"
    assert owners["B1C1_0"] == "C1"
    internal = [lane_id for lane_id in owners if lane_id.startswith(":B1_")]
    assert internal
    assert all(owners[lane_id] == "B1" for lane_id in internal)


def test_grid_env_smoke_on_3x3(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_3X3,
        DemandName.BALANCED,
        horizon_s=60,
        insert_end_s=20,
    )
    env = GridEnv(spec, decision_interval_s=5, neighbors=True, work_dir=tmp_path / "env")
    try:
        observations, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        assert env.agents == _AGENTS_3X3
        assert observations["B1"].shape == (GRID_OBS_DIM,)
        actions = {agent: 0 for agent in env.agents}
        _obs, rewards, terminations, truncations, info = env.step(actions)
        assert all(not flag for flag in terminations.values())
        assert all(not flag for flag in truncations.values())
        assert sum(rewards.values()) == pytest.approx(
            -sum(info[agent]["time_loss_s"] for agent in env.agents)
        )
    finally:
        env.close()


def test_baseline_smoke_on_3x3(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_3X3,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    seed = EvalSeed(900_000_000)
    score = score_episode(ControllerName.FIXED_TIME, spec, seed, tmp_path / "fixed")
    assert score.mean_time_loss_s is not None
    assert score.throughput > 0
    assert score.unfinished == 0


@pytest.mark.parametrize(
    "algorithm",
    (
        ControllerName.PPO_INDEPENDENT,
        ControllerName.PPO_SHARED,
        ControllerName.PPO_NEIGHBORS,
    ),
)
def test_3x3_ppo_arms_smoke(tmp_path: Path, algorithm: ControllerName) -> None:
    spec = scenario(
        NetworkLayout.GRID_3X3,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    neighbors = algorithm is ControllerName.PPO_NEIGHBORS
    checkpoints = train_grid(
        spec,
        tmp_path / "checkpoints" / algorithm.value,
        algorithm,
        algorithm_seeds=(TrainSeed(0),),
        demand_pool=(TrainSeed(0), TrainSeed(1)),
        total_timesteps=64,
        n_envs=1,
        n_steps=64,
        batch_size=64,
        net_arch=(32, 32),
        decision_interval_s=5,
    )
    policy = GridPolicy.load(checkpoints[0])
    assert policy.agents == _AGENTS_3X3
    assert policy.neighbors is neighbors
    expected_dim = GRID_OBS_DIM if neighbors else OBS_DIM
    assert policy.obs_dim == expected_dim
    trips = run_grid_episode(policy, spec, EvalSeed(900_000_000), tmp_path / "run")
    assert summarize(trips).complete


def test_zeroshot_2x2_shared_and_neighbors_on_3x3(tmp_path: Path) -> None:
    source = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    target = scenario(
        NetworkLayout.GRID_3X3,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    seed = EvalSeed(900_000_000)
    for algorithm in (ControllerName.PPO_SHARED, ControllerName.PPO_NEIGHBORS):
        checkpoints = train_grid(
            source,
            tmp_path / "source" / algorithm.value,
            algorithm,
            algorithm_seeds=(TrainSeed(0),),
            demand_pool=(TrainSeed(0),),
            total_timesteps=64,
            n_envs=1,
            n_steps=64,
            batch_size=64,
            net_arch=(32, 32),
            decision_interval_s=5,
        )
        record = evaluate_controller(
            algorithm,
            target,
            (seed,),
            tmp_path / "eval" / algorithm.value,
            checkpoints=checkpoints,
            allow_transfer=True,
        )
        assert record.controller == f"{algorithm.value}_zeroshot_grid_2x2"
        assert record.summary.mean_time_loss_s is not None
        assert record.config["settings"]["transfer_from"] == "grid_2x2"
        policy = GridPolicy.load(checkpoints[0]).remount(_AGENTS_3X3)
        assert policy.agents == _AGENTS_3X3
        trips = run_grid_episode(policy, target, seed, tmp_path / "xfer" / algorithm.value)
        assert summarize(trips).complete
