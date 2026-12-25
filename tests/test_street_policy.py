from pathlib import Path

import numpy as np
import pytest
import torch

from signalflow.approach_control import build_street_grid
from signalflow.approach_policy import CarView
from signalflow.domain import Changing, DemandName, Direction, GreenPhase, Serving, TrainSeed
from signalflow.scenarios import corridors, departures
from signalflow.street_policy import (
    FLOW_MEMORY_S,
    Corridors,
    Memory,
    StreetNet,
    StreetPolicy,
    run_street_hour,
)
from signalflow.turning import SUMO_DRIVERS


@pytest.fixture(scope="module")
def net(tmp_path_factory: pytest.TempPathFactory) -> Path:
    dest = tmp_path_factory.mktemp("net") / "net.xml"
    return build_street_grid([150, 300, 200], [120, 250], dest, {"A0B0": 180, "B0A0": 180})


@pytest.fixture(scope="module")
def roads(net: Path) -> Corridors:
    return Corridors(net)


@pytest.fixture
def policy() -> StreetPolicy:
    torch.manual_seed(0)
    return StreetPolicy(StreetNet(16, 16))


def _stop_gaps(roads: Corridors, light: str, travel: Direction) -> list[float]:
    corridor, _ = roads.place[light, travel]
    return [round(gap) for gap in np.diff(roads.stops[corridor])]


def test_a_street_can_be_longer_or_shorter_than_the_map_shows(net: Path) -> None:
    plain = build_street_grid([150, 300, 200], [120, 250], net.with_name("plain.net.xml"))
    assert _stop_gaps(Corridors(net), "A0", Direction.EAST) == [180]
    assert _stop_gaps(Corridors(net), "B0", Direction.WEST) == [180]
    assert _stop_gaps(Corridors(plain), "A0", Direction.EAST) == [300]


def test_cars_go_straight_on_even_where_a_detour_is_shorter(tmp_path: Path) -> None:
    streets = {"A0B0": 400, "B0A0": 400}
    net = build_street_grid([100, 100, 100], [100, 100, 100], tmp_path / "net.xml", streets)
    (road,) = (road for road in corridors(net) if road.entry_edge == "left0A0")
    assert road.edges == ("left0A0", "A0B0", "B0right0")


def test_flow_counts_cars_that_enter_a_street(roads: Corridors) -> None:
    corridor, _ = roads.place["A0", Direction.EAST]
    lane_of = {place: lane for lane, place in roads.lanes.items()}
    first, second = lane_of[corridor, 0], lane_of[corridor, 2]
    memory = Memory(roads)
    memory.see_cars({"car": first})
    memory.see_cars({"car": first})
    memory.see_cars({"car": second})
    after = 1 - 1 / FLOW_MEMORY_S
    assert memory.flow[corridor] == pytest.approx(
        [after**2 / FLOW_MEMORY_S, 1 / FLOW_MEMORY_S, 0], abs=1e-12
    )


def test_a_light_remembers_how_long_its_last_greens_were(roads: Corridors) -> None:
    memory = Memory(roads)
    yellow = Changing(GreenPhase.NS, GreenPhase.EW, 4)
    memory.see_change("A0", Serving(GreenPhase.NS, 16), Serving(GreenPhase.NS, 17))
    memory.see_change("A0", Serving(GreenPhase.NS, 17), yellow)
    assert memory.last_green_s["A0"] == {GreenPhase.NS: 18, GreenPhase.EW: 0}


def test_only_lights_past_the_minimum_green_may_switch(
    roads: Corridors, policy: StreetPolicy
) -> None:
    with torch.no_grad():
        policy.net.c.weight.zero_()
        policy.net.c.bias.fill_(1.0)
        policy.net.o.weight.fill_(1.0)  # every answer is "switch"
    states = {"A0": Serving(GreenPhase.NS, 8), "B0": Serving(GreenPhase.EW, 9)}
    cars = [CarView(next(iter(roads.lanes)), 20.0, 10.0, 1)]
    asked = policy.requests(roads, cars, states, Memory(roads))
    assert asked == {"A0": GreenPhase.NS, "B0": GreenPhase.NS}


def test_a_saved_network_drives_the_same_hour(
    net: Path, policy: StreetPolicy, tmp_path: Path
) -> None:
    policy.save(tmp_path / "net.pt")
    cars = departures(corridors(net), DemandName.BALANCED, TrainSeed(3), 200)
    scores = [
        run_street_hour(
            net, cars, each, tmp_path / name, seed=3, horizon_s=400, drivers=SUMO_DRIVERS
        )
        for name, each in (("a", policy), ("b", StreetPolicy.load(tmp_path / "net.pt")))
    ]
    assert scores[0] == scores[1]
    assert scores[0].cars == len(cars)
