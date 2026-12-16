"""Per-vehicle delay from a SUMO tripinfo file.

The 95th percentile is the nearest rank: sort arrived ``timeLoss`` values and
take the index ``ceil(0.95 * n) - 1``. For five trips that is the maximum.
Unfinished trips are counted and left out of both statistics.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from signalflow.domain import DelayMetrics, Trip, TripEnding

# SUMO writes vaporized="end" when write-unfinished is on and the simulation
# stops while the vehicle is still running. That is not a teleport.
_END_OF_SIMULATION = "end"
_TELEPORT = "teleport"


def parse_tripinfo_xml(text: str) -> tuple[Trip, ...]:
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError("tripinfo XML is not well formed") from exc
    trips = []
    for element in root.iter("tripinfo"):
        trips.append(_trip_from_element(element))
    return tuple(trips)


def parse_tripinfo(path: Path) -> tuple[Trip, ...]:
    return parse_tripinfo_xml(path.read_text())


def summarize(trips: tuple[Trip, ...] | list[Trip]) -> DelayMetrics:
    arrived = [trip.time_loss_s for trip in trips if trip.ending is TripEnding.ARRIVED]
    unfinished = sum(trip.ending is TripEnding.UNFINISHED for trip in trips)
    teleports = sum(trip.ending is TripEnding.TELEPORTED for trip in trips)
    removed = sum(trip.ending is TripEnding.REMOVED for trip in trips)
    if not arrived:
        return DelayMetrics(
            mean_time_loss_s=None,
            p95_time_loss_s=None,
            throughput=0,
            unfinished=unfinished,
            teleports=teleports,
            removed=removed,
        )
    return DelayMetrics(
        mean_time_loss_s=sum(arrived) / len(arrived),
        p95_time_loss_s=_percentile_95(arrived),
        throughput=len(arrived),
        unfinished=unfinished,
        teleports=teleports,
        removed=removed,
    )


def _percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    index = math.ceil(0.95 * len(ordered)) - 1
    return ordered[index]


def _trip_from_element(element: ET.Element) -> Trip:
    vehicle_id = element.get("id")
    time_loss = element.get("timeLoss")
    arrival = element.get("arrival")
    if vehicle_id is None or time_loss is None or arrival is None:
        raise ValueError("tripinfo is missing id, timeLoss, or arrival")
    try:
        loss = float(time_loss)
        arrival_s = float(arrival)
    except ValueError as exc:
        raise ValueError("tripinfo timeLoss or arrival is not a number") from exc
    return Trip(
        vehicle_id=vehicle_id,
        time_loss_s=loss,
        ending=_ending(arrival_s, element.get("vaporized") or ""),
    )


def _ending(arrival_s: float, vaporized: str) -> TripEnding:
    if vaporized == _TELEPORT:
        return TripEnding.TELEPORTED
    if vaporized not in ("", _END_OF_SIMULATION):
        return TripEnding.REMOVED
    if arrival_s < 0:
        return TripEnding.UNFINISHED
    return TripEnding.ARRIVED
