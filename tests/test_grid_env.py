"""The 2x2 env: compass lanes, local rewards, neighbor queues."""

from pathlib import Path

import pytest

from signalflow.domain import DemandName, Direction, NetworkLayout, TrainSeed
from signalflow.grid_env import GridEnv, queue_slice
from signalflow.junctions import compass_approaches, neighbor_map
from signalflow.observe import APPROACH_ORDER, GRID_OBS_DIM, OBS_DIM
from signalflow.scenarios import _sumolib, _travel_direction, build_network, scenario


def test_every_junction_uses_the_same_compass_order(tmp_path: Path) -> None:
    net_path = build_network(NetworkLayout.GRID_2X2, tmp_path / "net.xml")
    net = _sumolib().net.readNet(str(net_path))
    neighbors = neighbor_map(net_path)
    assert neighbors["A0"][Direction.NORTH] == "A1"
    assert neighbors["A0"][Direction.EAST] == "B0"
    assert neighbors["A0"][Direction.SOUTH] is None
    assert neighbors["A0"][Direction.WEST] is None
    assert neighbors["B1"][Direction.SOUTH] == "B0"
    assert neighbors["B1"][Direction.WEST] == "A1"
    for tls_id in ("A0", "A1", "B0", "B1"):
        lanes = compass_approaches(net_path, tls_id)
        directions = tuple(_travel_direction(net.getLane(lane.lane_id).getEdge()) for lane in lanes)
        assert directions == APPROACH_ORDER


def test_local_reward_partitions_the_lanes_and_neighbor_queues_match(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=60,
        insert_end_s=20,
    )
    env = GridEnv(spec, decision_interval_s=5, neighbors=True, work_dir=tmp_path / "run")
    try:
        observations, info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        lanes = [lane for group in env.approach_lane_ids.values() for lane in group]
        assert len(lanes) == len(set(lanes)) == 16
        assert observations["A0"].shape == (GRID_OBS_DIM,)
        assert observations["A0"][:OBS_DIM].shape == (OBS_DIM,)
        # North of A0 is A1. East is B0. South and west are the fringe.
        north = observations["A0"][OBS_DIM : OBS_DIM + 4]
        assert north == pytest.approx(queue_slice(observations["A1"]))
        assert observations["A0"][OBS_DIM + 4 : OBS_DIM + 8] == pytest.approx(
            queue_slice(observations["B0"])
        )
        assert observations["A0"][OBS_DIM + 8 :] == pytest.approx(0.0)
        before = {agent: info[agent]["waiting"] for agent in env.agents}
        actions = {agent: 0 for agent in env.agents}
        _obs, rewards, terminations, truncations, info = env.step(actions)
        assert all(not flag for flag in terminations.values())
        assert all(not flag for flag in truncations.values())
        for agent in env.agents:
            assert rewards[agent] == pytest.approx(before[agent] - info[agent]["waiting"])
        assert sum(rewards.values()) == pytest.approx(
            sum(before.values()) - sum(info[agent]["waiting"] for agent in env.agents)
        )
    finally:
        env.close()


def test_grid_env_rejects_one_intersection() -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=10, insert_end_s=5)
    with pytest.raises(ValueError, match="2x2"):
        GridEnv(spec)


def test_a_local_observation_stays_thirteen_floats(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=30,
        insert_end_s=10,
    )
    env = GridEnv(spec, decision_interval_s=5, neighbors=False, work_dir=tmp_path / "local")
    try:
        observations, _info = env.reset(seed=1, options={"demand_seed": TrainSeed(0)})
        assert observations["B1"].shape == (OBS_DIM,)
        assert float(observations["B1"].min()) >= 0.0
        assert float(observations["B1"].max()) <= 1.0
    finally:
        env.close()
