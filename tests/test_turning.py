from collections import Counter
from pathlib import Path

import pytest

from signalflow.domain import DemandName, NetworkLayout, TrainSeed
from signalflow.scenarios import build_network, corridors, departures, render_routes
from signalflow.turning import TurnShares, road_turns, score_hour, turning_departures

_SEED = TrainSeed(7)
_INSERT_END_S = 3300


@pytest.fixture(scope="module")
def grid(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_network(NetworkLayout.GRID_3X3, tmp_path_factory.mktemp("net") / "net.xml")


def test_without_turns_the_cars_are_the_straight_scenario(grid: Path) -> None:
    straight = departures(corridors(grid), DemandName.BALANCED, _SEED, _INSERT_END_S)
    shares = TurnShares(0, 0)
    turning = turning_departures(grid, DemandName.BALANCED, _SEED, _INSERT_END_S, shares)
    assert turning == straight


def test_turning_keeps_when_and_where_every_car_enters(grid: Path) -> None:
    straight = departures(corridors(grid), DemandName.RUSH_EW, _SEED, _INSERT_END_S)
    turning = turning_departures(grid, DemandName.RUSH_EW, _SEED, _INSERT_END_S, TurnShares())
    assert [(v.vehicle_id, v.depart_s, v.entry_edge) for v in turning] == [
        (v.vehicle_id, v.depart_s, v.entry_edge) for v in straight
    ]


def test_cars_turn_with_the_given_shares_and_drive_until_they_leave(grid: Path) -> None:
    ways = road_turns(grid)
    shares = TurnShares(left=0.2, right=0.05)
    cars = turning_departures(grid, DemandName.RUSH_EW, _SEED, _INSERT_END_S, shares)
    taken = Counter(ways[a][b] for v in cars for a, b in zip(v.edges, v.edges[1:], strict=False))
    total = sum(taken.values())
    assert taken["l"] / total == pytest.approx(0.2, abs=0.01)
    assert taken["r"] / total == pytest.approx(0.05, abs=0.01)
    assert all(not ways[v.edges[-1]] for v in cars)


def test_a_left_turn_from_the_west_leads_north(grid: Path) -> None:
    assert road_turns(grid)["left0A0"] == {"A0A1": "l", "A0B0": "s", "A0bottom0": "r"}


def test_turn_shares_are_probabilities() -> None:
    with pytest.raises(ValueError):
        TurnShares(0.7, 0.4)
    with pytest.raises(ValueError):
        TurnShares(-0.1, 0.1)


def test_the_score_counts_cars_that_did_not_arrive_or_never_got_in(tmp_path: Path) -> None:
    path = tmp_path / "tripinfo.xml"
    path.write_text(
        "<tripinfos>"
        '<tripinfo id="a" arrival="90.00" departDelay="0.00" timeLoss="5.00"/>'
        '<tripinfo id="b" arrival="-1.00" departDelay="10.00" timeLoss="300.00"/>'
        '<tripinfo id="c" arrival="-1.00" departDelay="600.00" timeLoss="0.00"/>'
        "</tripinfos>"
    )
    score = score_hour(path)
    assert score.mean_delay_s == pytest.approx((5 + 310 + 600) / 3)
    assert score.p95_delay_s == 600
    assert (score.cars, score.unfinished) == (3, 2)


def test_routes_name_the_drivers(grid: Path) -> None:
    cars = departures(corridors(grid), DemandName.BALANCED, _SEED, 60)
    assert 'sigma="0" speedDev="0"' in render_routes(cars)
    assert 'sigma="0.5" speedDev="0.1"' in render_routes(cars, 0.5, 0.1)
