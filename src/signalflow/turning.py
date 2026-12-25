"""Traffic with turning cars, and a delay that counts every car.

Cars enter as in ``scenarios.departures``: the same seed gives the same cars on
the same roads at the same seconds. At every light a car turns left or right
with a fixed probability. Those draws have their own stream, so shares of zero
give back the straight routes.

``metrics.summarize`` leaves unfinished trips out and lets the run fail. With
turning cars a bad controller can jam the streets for the whole hour, and that
is the result. So the delay here is over every scheduled car: its ``timeLoss``
up to the end of the hour plus the time it waited for a gap to enter, whether
or not it arrived.
"""

from __future__ import annotations

import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

from signalflow.domain import DemandName, Departure, EvalSeed, TrainSeed
from signalflow.scenarios import _sumolib, corridors, departures


@dataclass(frozen=True, slots=True)
class TurnShares:
    """Chance to turn left or right at each light. The other cars go straight."""

    left: float = 0.1
    right: float = 0.1

    def __post_init__(self) -> None:
        if self.left < 0 or self.right < 0 or self.left + self.right > 1:
            raise ValueError("turn shares are probabilities and add up to at most 1")


@dataclass(frozen=True, slots=True)
class Drivers:
    """SUMO's ``sigma`` and ``speedDev``. The project's drivers have neither."""

    sigma: float = 0.0
    speed_spread: float = 0.0


PERFECT_DRIVERS = Drivers()
SUMO_DRIVERS = Drivers(sigma=0.5, speed_spread=0.1)


@dataclass(frozen=True, slots=True)
class HourScore:
    mean_delay_s: float
    p95_delay_s: float
    cars: int
    unfinished: int


def turning_departures(
    net_path: Path,
    demand: DemandName,
    seed: TrainSeed | EvalSeed,
    insert_end_s: int,
    shares: TurnShares,
) -> tuple[Departure, ...]:
    ways = {road: {t: to for to, t in out.items()} for road, out in road_turns(net_path).items()}
    rng = random.Random(seed.value * 7919 + 13)
    vehicles = []
    for vehicle in departures(corridors(net_path), demand, seed, insert_end_s):
        path = [vehicle.entry_edge]
        while ways[path[-1]]:
            draw = rng.random()
            turn = "l" if draw < shares.left else "r" if draw < shares.left + shares.right else "s"
            path.append(ways[path[-1]][turn])
        vehicles.append(replace(vehicle, edges=tuple(path)))
    return tuple(vehicles)


def score_hour(tripinfo_path: Path) -> HourScore:
    """Needs a tripinfo file with unfinished and undeparted cars in it."""

    trips = ET.parse(tripinfo_path).getroot().findall("tripinfo")
    delays = sorted(float(t.get("timeLoss")) + float(t.get("departDelay")) for t in trips)
    return HourScore(
        mean_delay_s=sum(delays) / len(delays),
        p95_delay_s=delays[math.ceil(0.95 * len(delays)) - 1],
        cars=len(delays),
        unfinished=sum(float(t.get("arrival")) < 0 for t in trips),
    )


def road_turns(net_path: Path) -> dict[str, dict[str, str]]:
    """For every road, the roads it leads to and SUMO's letter for that turn: r, s, or l."""

    return {
        edge.getID(): {
            connection.getTo().getID(): connection.getDirection()
            for connections in edge.getOutgoing().values()
            for connection in connections
        }
        for edge in _sumolib().net.readNet(str(net_path)).getEdges()
    }
