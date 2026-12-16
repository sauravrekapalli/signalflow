import pytest

from signalflow.domain import TripEnding
from signalflow.metrics import parse_tripinfo_xml, summarize


def _trip(vehicle_id: str, time_loss: str, arrival: str, vaporized: str = "") -> str:
    return (
        f'<tripinfo id="{vehicle_id}" timeLoss="{time_loss}" '
        f'arrival="{arrival}" vaporized="{vaporized}"/>'
    )


def _document(trips: list[str]) -> str:
    body = "\n".join(trips)
    return f"<tripinfos>\n{body}\n</tripinfos>"


def test_mean_and_p95_match_a_hand_calculation() -> None:
    # Losses 10, 20, 30, 40, 100.
    # Mean = 200 / 5 = 40.
    # p95 index = ceil(0.95 * 5) - 1 = 4, so the value is 100.
    xml = _document(
        [
            _trip("a", "10", "1"),
            _trip("b", "20", "2"),
            _trip("c", "30", "3"),
            _trip("d", "40", "4"),
            _trip("e", "100", "5"),
        ]
    )
    metrics = summarize(parse_tripinfo_xml(xml))
    assert metrics.mean_time_loss_s == 40
    assert metrics.p95_time_loss_s == 100
    assert metrics.throughput == 5
    assert metrics.unfinished == 0
    assert metrics.teleports == 0
    assert metrics.removed == 0
    assert metrics.complete


def test_unfinished_trips_are_counted_and_left_out_of_the_mean() -> None:
    # Arrived losses 10, 20, 30, 40. One unfinished trip reports timeLoss 1000
    # because the simulation ended. Mean of the arrived trips is 25.
    # Including 1000 would make the mean 220.
    # p95 index = ceil(0.95 * 4) - 1 = 3, so the value is 40.
    xml = _document(
        [
            _trip("a", "10", "1"),
            _trip("b", "20", "2"),
            _trip("c", "30", "3"),
            _trip("d", "40", "4"),
            _trip("stuck", "1000", "-1", "end"),
        ]
    )
    trips = parse_tripinfo_xml(xml)
    assert trips[-1].ending is TripEnding.UNFINISHED
    metrics = summarize(trips)
    assert metrics.mean_time_loss_s == 25
    assert metrics.p95_time_loss_s == 40
    assert metrics.throughput == 4
    assert metrics.unfinished == 1
    assert metrics.complete is False


def test_a_teleported_arrival_is_not_throughput() -> None:
    xml = _document(
        [
            _trip("ok", "10", "5"),
            _trip("jumped", "5", "20", "teleport"),
            _trip("hit", "8", "-1", "collision"),
        ]
    )
    trips = parse_tripinfo_xml(xml)
    assert trips[1].ending is TripEnding.TELEPORTED
    assert trips[2].ending is TripEnding.REMOVED
    metrics = summarize(trips)
    assert metrics.throughput == 1
    assert metrics.mean_time_loss_s == 10
    assert metrics.teleports == 1
    assert metrics.removed == 1
    assert metrics.unfinished == 0
    assert metrics.complete is False


def test_malformed_tripinfo_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_tripinfo_xml("<tripinfos>")
    with pytest.raises(ValueError):
        parse_tripinfo_xml("<tripinfos><tripinfo id='a' arrival='1'/></tripinfos>")
