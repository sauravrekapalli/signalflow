"""The 2x2 env: compass lanes, local rewards, neighbor queues."""

from pathlib import Path

import pytest
import torch

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    SHORT_MIN_GREEN_S,
    DemandName,
    Direction,
    EvalSeed,
    NetworkLayout,
    TrainSeed,
    TripEnding,
)
from signalflow.grid_env import GridEnv, queue_slice
from signalflow.junctions import compass_approaches, lane_owners, neighbor_map
from signalflow.metrics import summarize
from signalflow.observe import (
    APPROACH_ORDER,
    CELL_OBS_DIM,
    GREEN_ELAPSED,
    GRID_OBS_DIM,
    IN_TRANSITION,
    MIN_GREEN,
    N_CELLS,
    N_STREET_CELLS,
    NEIGHBOR_CELL_OBS_DIM,
    OBS_DIM,
    PHASE_NS,
    PHASE_OBS_DIM,
    QUEUE_START,
    SIGNAL_DIM,
    SPEED_OBS_DIM,
    can_switch,
    cell_occupancy,
    signal_features,
    slowness,
)
from signalflow.ppo_grid import GridPolicy, _make_policy
from signalflow.scenarios import (
    _sumolib,
    _travel_direction,
    build_network,
    junction_ids,
    scenario,
)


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
        actions = {agent: 0 for agent in env.agents}
        _obs, rewards, terminations, truncations, info = env.step(actions)
        assert all(not flag for flag in terminations.values())
        assert all(not flag for flag in truncations.values())
        for agent in env.agents:
            assert rewards[agent] == pytest.approx(-info[agent]["time_loss_s"])
            assert rewards[agent] <= 0.0
        assert sum(rewards.values()) == pytest.approx(
            -sum(info[agent]["time_loss_s"] for agent in env.agents)
        )
    finally:
        env.close()


def _policy_reading(index: int) -> GridPolicy:
    """A shared policy whose action is the sign of one observation coordinate."""

    policy = _make_policy(
        junction_ids(NetworkLayout.GRID_2X2),
        shared=True,
        neighbors=False,
        hidden=(4,),
        seed=0,
    )
    net = policy.modules()[0]
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.actor[0].weight[0, index] = 8.0
        net.policy_head.weight[1, 0] = 8.0
        net.policy_head.bias[0] = 0.1
    return policy


def test_the_switch_decision_changes_the_action(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=30,
        insert_end_s=10,
    )
    env = GridEnv(spec, decision_interval_s=5, neighbors=False, work_dir=tmp_path / "flag")
    try:
        first, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        held = {agent: 0 for agent in env.agents}
        second, _rewards, _terminated, _truncated, _info = env.step(held)
    finally:
        env.close()
    start = first["A0"]
    opened = second["A0"]
    assert start[MIN_GREEN] == 0.0
    assert opened[MIN_GREEN] == 1.0
    reader = _policy_reading(MIN_GREEN)
    assert reader.action("A0", start) != reader.action("A0", opened)
    quiet = opened.copy()
    queued = opened.copy()
    quiet[QUEUE_START : QUEUE_START + 4] = 0.0
    queued[QUEUE_START : QUEUE_START + 4] = 1.0
    queues = _policy_reading(QUEUE_START)
    assert queues.action("A0", quiet) != queues.action("A0", queued)


@pytest.mark.parametrize("min_green_s", [MIN_GREEN_S, SHORT_MIN_GREEN_S])
def test_a_green_can_end_after_the_minimum_of_its_scenario(
    tmp_path: Path, min_green_s: int
) -> None:
    spec = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=30,
        insert_end_s=10,
        min_green_s=min_green_s,
    )
    env = GridEnv(spec, decision_interval_s=1, neighbors=False, work_dir=tmp_path / "rule")
    seen = []
    try:
        observed, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        for _ in range(min_green_s + 1):
            seen.append(observed["A0"])
            observed, *_rest = env.step({agent: 1 for agent in env.agents})
    finally:
        env.close()
    assert [row[MIN_GREEN] for row in seen[:-1]] == [0.0] * (min_green_s - 1) + [1.0]
    assert [row[IN_TRANSITION] for row in seen] == [0.0] * min_green_s + [1.0]


def test_every_lane_has_one_owner(tmp_path: Path) -> None:
    net_path = build_network(NetworkLayout.GRID_2X2, tmp_path / "net.xml")
    owners = lane_owners(net_path)
    assert set(owners.values()) == {"A0", "A1", "B0", "B1"}
    # A lane between A0 and A1 is A1's approach, not also A0's exit.
    assert owners["A0A1_0"] == "A1"
    assert owners["A0bottom0_0"] == "A0"
    internal = [lane_id for lane_id in owners if lane_id.startswith(":A0_")]
    assert internal
    assert all(owners[lane_id] == "A0" for lane_id in internal)


def _episode_time_loss(policy, work_dir: Path) -> tuple[float, float]:
    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED)
    env = GridEnv(spec, decision_interval_s=5, neighbors=False, work_dir=work_dir)
    try:
        obs, _info = env.reset(options={"demand_seed": EvalSeed(900_000_000)})
        reward_sum = 0.0
        while True:
            actions = {agent: policy(obs[agent]) for agent in env.agents}
            obs, rewards, _terminated, truncated, info = env.step(actions)
            reward_sum += sum(rewards.values())
            if truncated[env.agents[0]]:
                trips = info[env.agents[0]]["trips"]
                break
    finally:
        env.close()
    metrics = summarize(trips)
    assert metrics.complete
    trip_sum = sum(trip.time_loss_s for trip in trips if trip.ending is TripEnding.ARRIVED)
    return reward_sum, trip_sum


def _switch_at_min_green(observation) -> int:
    return 0 if float(observation[PHASE_NS]) < 0.5 else 1


def _hold_for_30s(observation) -> int:
    elapsed_s = float(observation[GREEN_ELAPSED]) * MAX_GREEN_S
    phase_ns = float(observation[PHASE_NS]) > 0.5
    switch = elapsed_s >= 25
    if phase_ns:
        return 1 if switch else 0
    return 0 if switch else 1


def test_time_loss_reward_matches_tripinfo(tmp_path: Path) -> None:
    short_reward, short_trips = _episode_time_loss(_switch_at_min_green, tmp_path / "s10")
    long_reward, long_trips = _episode_time_loss(_hold_for_30s, tmp_path / "s30")
    # 30 s greens have the lower tripinfo sum, and the reward (already negative) agrees.
    assert long_trips < short_trips
    assert long_reward > short_reward
    for reward_sum, trip_sum in ((short_reward, short_trips), (long_reward, long_trips)):
        assert abs(-reward_sum - trip_sum) / trip_sum < 0.01


def test_grid_env_rejects_one_intersection() -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=10, insert_end_s=5)
    with pytest.raises(ValueError, match="grid layout"):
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


def test_neighbor_phase_reports_each_neighbors_light(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED, horizon_s=60, insert_end_s=20)
    env = GridEnv(
        spec,
        decision_interval_s=5,
        neighbors=True,
        neighbor_phase=True,
        work_dir=tmp_path / "phase",
    )
    try:
        observations, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        assert observations["A0"].shape == (PHASE_OBS_DIM,)
        for _step in range(4):
            # Only B0, east of A0, asks for east-west, so the two neighbors differ.
            observations, *_rest = env.step({agent: int(agent == "B0") for agent in env.agents})
        north, east, south, west = observations["A0"][GRID_OBS_DIM:].reshape(4, SIGNAL_DIM)
        assert north == pytest.approx(signal_features(observations["A1"]))
        assert east == pytest.approx(signal_features(observations["B0"]))
        assert north[0] == 1.0 and east[1] == 1.0
        assert not south.any() and not west.any()
    finally:
        env.close()


def test_a_request_matters_exactly_when_can_switch_says_so(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED, horizon_s=80, insert_end_s=20)

    def lights(flip_at: int) -> tuple[list[bool], list[str]]:
        env = GridEnv(spec, decision_interval_s=2, work_dir=tmp_path / f"flip-{flip_at}")
        flags, seen = [], []
        try:
            observations, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
            for step in range(12):
                flags.append(bool(can_switch(observations["A0"])))
                observations, *_rest = env.step(
                    {agent: int(step == flip_at) for agent in env.agents}
                )
                seen.append(str(observations["A0"][[0, 1, 3]]))
        finally:
            env.close()
        return flags, seen

    flags, never = lights(-1)
    assert True in flags and False in flags
    for step in range(flags.index(True) + 1):
        assert (lights(step)[1] != never) == flags[step]


def test_lane_cells_show_each_car_and_its_speed_to_its_next_two_signals(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.GRID_3X3, DemandName.RUSH_EW, horizon_s=200, insert_end_s=200)
    env = GridEnv(
        spec,
        decision_interval_s=2,
        neighbors=True,
        neighbor_phase=True,
        lane_cells=True,
        neighbor_cells=True,
        lane_speeds=True,
        work_dir=tmp_path / "cells",
    )
    # The straight link of each approach in SUMO's signal string.
    slot_of_link = {7: 0, 10: 1, 1: 2, 4: 3}
    try:
        observations, _info = env.reset(seed=0, options={"demand_seed": TrainSeed(0)})
        assert observations["A0"].shape == (SPEED_OBS_DIM,)
        assert not observations["A0"][PHASE_OBS_DIM:].any()
        for _step in range(75):
            observations, *_rest = env.step({agent: int(agent < "B1") for agent in env.agents})
        # SUMO's own list of the signals ahead of every car, with the distance to each.
        distances: dict[tuple[str, int], list[float]] = {}
        slow: dict[tuple[str, int], list[float]] = {}
        for vehicle_id in env._traci.vehicle.getIDList():
            ahead = env._traci.vehicle.getNextTLS(vehicle_id)
            for tls_id, link, distance_m, _shown in ahead[:2]:
                approach = (tls_id, slot_of_link[link])
                distances.setdefault(approach, []).append(distance_m)
                speed = env._traci.vehicle.getSpeed(vehicle_id)
                slow.setdefault(approach, []).append(slowness(speed))
        assert len(distances) > 20
        for agent in env.agents:
            cells = observations[agent][PHASE_OBS_DIM:CELL_OBS_DIM].reshape(4, N_CELLS)
            speeds = observations[agent][NEIGHBOR_CELL_OBS_DIM:].reshape(4, N_CELLS)
            for slot in range(4):
                cars = distances.get((agent, slot), [])
                assert cells[slot] == pytest.approx(cell_occupancy(cars), abs=1e-3)
                expected = cell_occupancy(cars, slow.get((agent, slot), []))
                assert speeds[slot] == pytest.approx(expected, abs=1e-3)
        assert 0 < speeds.max() <= 1
        # B1 is in the middle and A0 is in the south-west corner.
        around = {"B1": ("B2", "C1", "B0", "A1"), "A0": ("A1", "B0", None, None)}
        for agent, neighbors in around.items():
            streets = observations[agent][CELL_OBS_DIM:NEIGHBOR_CELL_OBS_DIM]
            streets = streets.reshape(4, 4, N_STREET_CELLS)
            for shown, neighbor in zip(streets, neighbors, strict=True):
                if neighbor is None:
                    assert not shown.any()
                    continue
                own = observations[neighbor][PHASE_OBS_DIM:CELL_OBS_DIM].reshape(4, N_CELLS)
                assert shown.any()
                assert (shown == own[:, :N_STREET_CELLS]).all()
    finally:
        env.close()
