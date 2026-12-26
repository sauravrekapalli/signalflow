import random
from pathlib import Path

import pytest

from signalflow.domain import (
    Corridor,
    DemandName,
    Direction,
    EvalSeed,
    NetworkLayout,
    TrainSeed,
)
from signalflow.scenarios import (
    bernoulli_seconds,
    build_network,
    corridors,
    departures,
    render_routes,
    scenario,
    scenario_by_name,
    write_routes,
)

_SEED = EvalSeed(900_000_000)

# Counts for seed 900000000, insert window [0, 3300), measured against the
# Bernoulli definition below. Per direction, summed over every corridor.
_DEPARTURES = {
    (NetworkLayout.SINGLE, DemandName.BALANCED): {
        Direction.NORTH: 260,
        Direction.SOUTH: 275,
        Direction.EAST: 248,
        Direction.WEST: 246,
    },
    (NetworkLayout.SINGLE, DemandName.RUSH_EW): {
        Direction.NORTH: 132,
        Direction.SOUTH: 148,
        Direction.EAST: 657,
        Direction.WEST: 622,
    },
    (NetworkLayout.GRID_2X2, DemandName.BALANCED): {
        Direction.NORTH: 521,
        Direction.SOUTH: 506,
        Direction.EAST: 508,
        Direction.WEST: 518,
    },
    (NetworkLayout.GRID_2X2, DemandName.RUSH_EW): {
        Direction.NORTH: 264,
        Direction.SOUTH: 243,
        Direction.EAST: 1288,
        Direction.WEST: 1304,
    },
}

_PATHS = {
    NetworkLayout.SINGLE: (
        ("east", "left0A0", ("left0A0", "A0right0")),
        ("north", "bottom0A0", ("bottom0A0", "A0top0")),
        ("south", "top0A0", ("top0A0", "A0bottom0")),
        ("west", "right0A0", ("right0A0", "A0left0")),
    ),
    NetworkLayout.GRID_2X2: (
        ("east", "left0A0", ("left0A0", "A0B0", "B0right0")),
        ("east", "left1A1", ("left1A1", "A1B1", "B1right1")),
        ("north", "bottom0A0", ("bottom0A0", "A0A1", "A1top0")),
        ("north", "bottom1B0", ("bottom1B0", "B0B1", "B1top1")),
        ("south", "top0A1", ("top0A1", "A1A0", "A0bottom0")),
        ("south", "top1B1", ("top1B1", "B1B0", "B0bottom1")),
        ("west", "right0B0", ("right0B0", "B0A0", "A0left0")),
        ("west", "right1B1", ("right1B1", "B1A1", "A1left1")),
    ),
}


def test_certain_and_impossible_arrivals_are_exact() -> None:
    assert bernoulli_seconds(0.0, 0, 100, random.Random(0)) == ()
    assert bernoulli_seconds(1.0, 0, 100, random.Random(0)) == tuple(range(100))
    with pytest.raises(ValueError):
        bernoulli_seconds(1.1, 0, 1, random.Random(0))


def test_same_seed_writes_the_same_route_file(tmp_path: Path) -> None:
    net_path = build_network(NetworkLayout.SINGLE, tmp_path / "net.xml")
    roads = corridors(net_path)
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=100, insert_end_s=50)
    first = render_routes(departures(roads, spec.demand, _SEED, spec.insert_end_s))
    second = render_routes(departures(roads, spec.demand, _SEED, spec.insert_end_s))
    other = render_routes(departures(roads, spec.demand, EvalSeed(900_000_001), spec.insert_end_s))
    assert first == second
    assert first != other
    assert "generated on" not in first
    assert str(tmp_path) not in first


def test_corridors_are_the_straight_roads(tmp_path: Path) -> None:
    for layout, expected in _PATHS.items():
        net_path = build_network(layout, tmp_path / f"{layout.value}.net.xml")
        roads = corridors(net_path)
        assert (
            tuple((road.direction.value, road.entry_edge, road.edges) for road in roads) == expected
        )


def test_official_departure_counts_and_rush_hour_shape(tmp_path: Path) -> None:
    for layout in (NetworkLayout.SINGLE, NetworkLayout.GRID_2X2):
        net_path = build_network(layout, tmp_path / f"{layout.value}.net.xml")
        roads = corridors(net_path)
        for demand in (DemandName.BALANCED, DemandName.RUSH_EW):
            vehicles = departures(roads, demand, _SEED, 3300)
            counts = {direction: 0 for direction in Direction}
            for vehicle in vehicles:
                counts[vehicle.direction] += 1
            assert counts == _DEPARTURES[(layout, demand)]
        balanced = departures(roads, DemandName.BALANCED, _SEED, 3300)
        rush = departures(roads, DemandName.RUSH_EW, _SEED, 3300)
        rush_ew = sum(item.direction in (Direction.EAST, Direction.WEST) for item in rush)
        rush_ns = sum(item.direction in (Direction.NORTH, Direction.SOUTH) for item in rush)
        assert rush_ew > 2 * rush_ns
        assert len(rush) > len(balanced)


def test_train_seed_can_generate_demand() -> None:
    roads = (Corridor(Direction.EAST, "in", ("in", "out")),)
    vehicles = departures(roads, DemandName.BALANCED, TrainSeed(1), insert_end_s=10)
    assert all(vehicle.edges == ("in", "out") for vehicle in vehicles)


def test_shifting_demand_changes_direction_during_the_hour(tmp_path: Path) -> None:
    roads = corridors(build_network(NetworkLayout.GRID_2X2, tmp_path / "net.xml"))
    drawn = departures(roads, DemandName.SHIFTING, _SEED, 3300)

    def share_east_west(start_s: int, end_s: int) -> float:
        window = [trip for trip in drawn if start_s <= trip.depart_s < end_s]
        along = [trip for trip in window if trip.direction in (Direction.EAST, Direction.WEST)]
        return len(along) / len(window)

    assert share_east_west(0, 1100) == pytest.approx(5 / 6, abs=0.05)
    assert share_east_west(1100, 2200) == pytest.approx(1 / 2, abs=0.07)
    assert share_east_west(2200, 3300) == pytest.approx(1 / 6, abs=0.05)
    assert len({trip.vehicle_id for trip in drawn}) == len(drawn)


def test_imperfect_drivers_change_only_the_vehicle_type(tmp_path: Path) -> None:
    layout = NetworkLayout.GRID_2X2
    roads = corridors(build_network(layout, tmp_path / "net.xml"))
    routes = {}
    for spec in (
        scenario_by_name("grid_2x2-balanced"),
        scenario_by_name("grid_2x2-balanced-imperfect"),
    ):
        dest = tmp_path / f"{spec.name}.xml"
        write_routes(roads, spec.demand, TrainSeed(3), 300, dest, spec.imperfect_drivers)
        routes[spec.name] = dest.read_text()
    perfect = routes["grid_2x2-balanced"]
    assert 'sigma="0" speedDev="0"' in perfect
    assert routes["grid_2x2-balanced-imperfect"] == perfect.replace(
        'sigma="0" speedDev="0"', 'sigma="0.5" speedDev="0.1"'
    )
