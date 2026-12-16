from pathlib import Path

import pytest

from signalflow.cli import fixed_time
from signalflow.domain import (
    DemandName,
    EvalSeed,
    IncompleteEpisode,
    NetworkLayout,
    TripEnding,
)
from signalflow.metrics import parse_tripinfo, summarize
from signalflow.runner import evaluate_fixed_time, inspect_network, run_episode
from signalflow.scenarios import scenario

_SEED = EvalSeed(900_000_000)

# Fixed-time delay on seed 900000000, one simulated hour, printed to 3 decimals.
_OFFICIAL = {
    "single-balanced": (1029, 12.704, 36.750, "d04e67eb4367ca8a"),
    "single-rush_ew": (1559, 14.684, 36.750, "6eda929043adfd48"),
    "grid_2x2-balanced": (2053, 19.279, 37.750, "c3e23459bf229e8b"),
    "grid_2x2-rush_ew": (3099, 25.941, 47.050, "d187e7e551870621"),
}

_NS_GREEN = "GGgrrrGGgrrr"
_NS_YELLOW = "yyyrrryyyrrr"
_EW_GREEN = "rrrGGgrrrGGg"
_EW_YELLOW = "rrryyyrrryyy"


def test_single_intersection_program(tmp_path: Path) -> None:
    report = inspect_network(NetworkLayout.SINGLE, tmp_path)
    assert report.lane_count == 8
    assert tuple(program.tls_id for program in report.signals) == ("A0",)
    _assert_fixed_program(report.signals[0])
    _assert_phase_clock(report, "A0")


def test_grid_has_four_signals(tmp_path: Path) -> None:
    report = inspect_network(NetworkLayout.GRID_2X2, tmp_path)
    assert report.lane_count == 24
    assert tuple(program.tls_id for program in report.signals) == ("A0", "A1", "B0", "B1")
    for program in report.signals:
        _assert_fixed_program(program)
        _assert_phase_clock(report, program.tls_id)


def test_same_seed_produces_the_same_trips(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.SINGLE,
        DemandName.BALANCED,
        horizon_s=200,
        insert_end_s=40,
    )
    first = run_episode(spec, _SEED, tmp_path / "a")
    second = run_episode(spec, _SEED, tmp_path / "b")
    assert first == second
    assert summarize(first).complete
    other = run_episode(spec, EvalSeed(900_000_001), tmp_path / "c")
    assert [trip.vehicle_id for trip in first] != [trip.vehicle_id for trip in other]


def test_a_horizon_shorter_than_travel_time_is_incomplete(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.SINGLE,
        DemandName.BALANCED,
        horizon_s=15,
        insert_end_s=15,
    )
    with pytest.raises(IncompleteEpisode):
        evaluate_fixed_time(spec, _SEED, tmp_path)
    trips = parse_tripinfo(tmp_path / "tripinfo.xml")
    assert trips
    assert all(trip.ending is TripEnding.UNFINISHED for trip in trips)
    assert summarize(trips).throughput == 0


def test_official_fixed_time_delay(tmp_path: Path) -> None:
    for spec in (
        scenario(NetworkLayout.SINGLE, DemandName.BALANCED),
        scenario(NetworkLayout.SINGLE, DemandName.RUSH_EW),
        scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED),
        scenario(NetworkLayout.GRID_2X2, DemandName.RUSH_EW),
    ):
        result = evaluate_fixed_time(spec, _SEED, tmp_path / spec.name)
        throughput, mean_s, p95_s, config = _OFFICIAL[spec.name]
        assert result.throughput == throughput
        assert round(result.mean_time_loss_s, 3) == mean_s
        assert round(result.p95_time_loss_s, 3) == p95_s
        assert result.config_hash == config
        assert result.unfinished == 0
        assert result.teleports == 0
        assert result.removed == 0
        assert result.controller.value == "fixed_time"
        assert result.git_commit


def test_cli_rejects_a_training_seed() -> None:
    with pytest.raises(SystemExit) as caught:
        fixed_time(["--seed", "1"])
    assert caught.value.code != 0


def _assert_fixed_program(program) -> None:
    assert program.link_count == 12
    assert len(set(program.controlled_lanes)) == 4
    assert tuple((phase.duration_s, phase.state) for phase in program.phases) == (
        (30.0, _NS_GREEN),
        (4.0, _NS_YELLOW),
        (30.0, _EW_GREEN),
        (4.0, _EW_YELLOW),
    )


def _assert_phase_clock(report, tls_id: str) -> None:
    observed = {
        observation.time_s: observation.state
        for observation in report.observations
        if observation.tls_id == tls_id
    }
    assert observed[0] == _NS_GREEN
    assert observed[30] == _NS_GREEN
    assert observed[31] == _NS_YELLOW
    assert observed[35] == _EW_GREEN
