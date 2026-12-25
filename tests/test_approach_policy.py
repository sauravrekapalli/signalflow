from pathlib import Path

import numpy as np
import pytest
import torch

from signalflow.approach_control import build_street_grid, run_hour
from signalflow.approach_lights import GREENS, RoadGreen, RoadLight, advance, allowed
from signalflow.approach_policy import (
    INPUTS,
    LEFT,
    NEAR_CELLS,
    SPEED_LIMIT_M_S,
    STRAIGHT,
    ApproachNet,
    ApproachPolicy,
    CarView,
    StreetMap,
)
from signalflow.domain import DemandName, NetworkLayout, TrainSeed
from signalflow.scenarios import build_network
from signalflow.turning import SUMO_DRIVERS, TurnShares, turning_departures

_CAR = 7.5 / SPEED_LIMIT_M_S  # one car as a share of a full cell


@pytest.fixture(scope="module")
def net_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_network(NetworkLayout.GRID_2X2, tmp_path_factory.mktemp("net") / "net.xml")


@pytest.fixture(scope="module")
def streets(net_path: Path) -> StreetMap:
    return StreetMap(net_path)


def _policy(seed: int) -> ApproachPolicy:
    torch.manual_seed(seed)
    return ApproachPolicy(ApproachNet())


def _dark(streets: StreetMap) -> dict[str, RoadLight]:
    return {light: RoadLight() for light in streets.lights}


def _road(streets: StreetMap, edge: str) -> int:
    return streets.lanes.index(f"{edge}_0")


def test_a_car_is_seen_by_its_driving_time_to_the_light(streets: StreetMap) -> None:
    road = _road(streets, "A0B0")
    position = streets.lengths[road] - 5.25 * SPEED_LIMIT_M_S
    car = CarView("A0B0_0", position, SPEED_LIMIT_M_S / 2, LEFT)
    seen = streets.observe([car], _dark(streets))
    cells = seen[road, : 4 * NEAR_CELLS].reshape(4, NEAR_CELLS)
    for row, share in zip(cells, (1, 0.5, 1, 0), strict=True):
        expected = np.zeros(NEAR_CELLS)
        expected[4:6] = 0.25 * share * _CAR, 0.75 * share * _CAR
        assert row == pytest.approx(expected, abs=1e-6)
    alone = streets.observe([], _dark(streets))
    touched = {streets.lanes[r] for r in np.flatnonzero((seen != alone).any(1))}
    # Its own road, the crossing roads that see it, the road behind, and the roads it can reach.
    assert "A0B0_0" in touched and "B0A0_0" not in touched


def test_a_car_inside_a_junction_counts_for_the_road_it_heads_to(streets: StreetMap) -> None:
    net_road, origin = _road(streets, "A0B0"), _road(streets, "left0A0")
    inside = next(
        lane
        for lane, place in streets._places.items()
        if place.origin == origin and place.part == STRAIGHT
    )
    seen = streets.observe([CarView(inside, 1.0, 5.0, STRAIGHT)], _dark(streets))
    assert seen[net_road, :NEAR_CELLS].sum() == pytest.approx(_CAR, abs=1e-6)
    assert seen[origin, 251:255] == pytest.approx([0, 1, 0, 0])


def test_streets_of_any_length_fit_the_same_network(tmp_path: Path) -> None:
    path = build_street_grid([120, 300, 210, 90], [250, 140, 180], tmp_path / "uneven.net.xml")
    streets = StreetMap(path)
    assert streets.lights == ("A0", "A1", "B0", "B1", "C0", "C1")
    assert streets.observe([], _dark(streets)).shape == (24, INPUTS)
    # A junction takes some meters of each block.
    road = _road(streets, "A0B0")
    assert 270 < streets.lengths[road] < 300
    asked = _policy(0).requests(streets, [], _dark(streets))
    assert set(asked) == set(streets.lights)


def test_turning_the_streets_by_90_degrees_turns_the_choice(streets: StreetMap) -> None:
    torch.manual_seed(1)
    net, inputs = ApproachNet(), torch.rand(5, 4, INPUTS)
    turned = {
        RoadGreen.NORTH_SOUTH: RoadGreen.EAST_WEST,
        RoadGreen.EAST_WEST: RoadGreen.NORTH_SOUTH,
        RoadGreen.SOUTHBOUND: RoadGreen.WESTBOUND,
        RoadGreen.WESTBOUND: RoadGreen.NORTHBOUND,
        RoadGreen.NORTHBOUND: RoadGreen.EASTBOUND,
        RoadGreen.EASTBOUND: RoadGreen.SOUTHBOUND,
    }
    order = [GREENS.index(turned[green]) for green in GREENS]
    current = torch.tensor([0, 1, 2, 3, 5])
    here = net(inputs, current)
    there = net(inputs.roll(1, 1), torch.tensor([order[c] for c in current]))
    assert torch.allclose(there[:, order], here, atol=1e-5)


def test_the_policy_only_asks_for_allowed_greens(streets: StreetMap) -> None:
    policy, lights = _policy(2), _dark(streets)
    rng = np.random.default_rng(0)
    for _ in range(300):
        cars = [
            CarView(lane, rng.uniform(0, 150), rng.uniform(0, 13), int(rng.integers(3)))
            for lane in streets.lanes
        ]
        asked = policy.requests(streets, cars, lights)
        for light, state in lights.items():
            assert asked[light] in (allowed(state) or (state.green,))
        lights = {light: advance(state, asked[light]) for light, state in lights.items()}


def test_a_saved_network_makes_the_same_choices(streets: StreetMap, tmp_path: Path) -> None:
    policy = _policy(3)
    policy.save(tmp_path / "net.pt")
    again = ApproachPolicy.load(tmp_path / "net.pt")
    inputs, current = torch.rand(6, 4, INPUTS), torch.arange(6)
    assert torch.equal(policy.net(inputs, current), again.net(inputs, current))


def test_an_hour_repeats_and_counts_every_car(net_path: Path, tmp_path: Path) -> None:
    cars = turning_departures(net_path, DemandName.BALANCED, TrainSeed(1), 40, TurnShares())
    policy = _policy(4)
    runs = [
        run_hour(
            net_path,
            cars,
            controller,
            tmp_path / str(k),
            seed=1,
            horizon_s=horizon_s,
            drivers=SUMO_DRIVERS,
        )
        for k, (controller, horizon_s) in enumerate(
            [(policy, 240), (policy, 240), (policy, 45), (None, 240)]
        )
    ]
    assert runs[0] == runs[1]
    assert {run.cars for run in runs} == {len(cars)}
    assert runs[2].unfinished == len(cars)
    assert runs[3].unfinished == 0
