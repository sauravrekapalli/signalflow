"""Incoming lanes and the through movements max-pressure scores.

Movements come from the network file, not from a hard-coded lane list. A
through connection (SUMO direction ``s``) is north-south or east-west based
on the direction the approach travels. Each incoming lane is counted once.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from signalflow.domain import Direction, GreenPhase
from signalflow.observe import APPROACH_ORDER
from signalflow.scenarios import _sumolib, _travel_direction


@dataclass(frozen=True, slots=True)
class Movement:
    incoming: str
    outgoing: str


@dataclass(frozen=True, slots=True)
class ApproachLane:
    lane_id: str
    length_m: float


def through_movements(net_path: Path) -> dict[str, dict[GreenPhase, tuple[Movement, ...]]]:
    """Through movement of each green, keyed by traffic-light id.

    Right and left share the incoming lane on this network, so they are not
    separate pressure terms. Counting them would triple the same queue.
    """

    net = _sumolib().net.readNet(str(net_path))
    found: dict[str, dict[GreenPhase, list[Movement]]] = {}
    for node in net.getNodes():
        if node.getType() != "traffic_light":
            continue
        grouped: dict[GreenPhase, list[Movement]] = {GreenPhase.NS: [], GreenPhase.EW: []}
        for connection in node.getConnections():
            if connection.getDirection() != "s":
                continue
            incoming = connection.getFromLane()
            direction = _travel_direction(incoming.getEdge())
            phase = (
                GreenPhase.NS if direction in (Direction.NORTH, Direction.SOUTH) else GreenPhase.EW
            )
            grouped[phase].append(
                Movement(incoming=incoming.getID(), outgoing=connection.getToLane().getID())
            )
        found[node.getID()] = {
            phase: tuple(sorted(moves, key=lambda item: item.incoming))
            for phase, moves in grouped.items()
        }
    if not found:
        raise RuntimeError(f"no traffic lights in {net_path}")
    for tls_id, phases in found.items():
        for phase, moves in phases.items():
            if len(moves) != 2:
                raise RuntimeError(f"{tls_id} {phase.value} has {len(moves)} through movements")
    return found


def approach_lanes(net_path: Path, tls_id: str) -> tuple[ApproachLane, ...]:
    """Incoming lanes of one signal, sorted by lane id.

    The sort is the observation order. A later agent that reads the same
    junction builds the same vector.
    """

    net = _sumolib().net.readNet(str(net_path))
    node = net.getNode(tls_id)
    lengths: dict[str, float] = {}
    for connection in node.getConnections():
        lane = connection.getFromLane()
        lane_id = lane.getID()
        if lane_id.startswith(":"):
            continue
        lengths[lane_id] = float(lane.getLength())
    if not lengths:
        raise RuntimeError(f"{tls_id} has no incoming lanes")
    return tuple(ApproachLane(lane_id, lengths[lane_id]) for lane_id in sorted(lengths))


def compass_approaches(net_path: Path, tls_id: str) -> tuple[ApproachLane, ...]:
    """Incoming lanes in north, east, south, west order of travel.

    One lane per direction. The same slot is the same movement at every
    junction, which is what lets one policy run at all four corners.
    """

    net = _sumolib().net.readNet(str(net_path))
    node = net.getNode(tls_id)
    by_direction: dict[Direction, ApproachLane] = {}
    for connection in node.getConnections():
        lane = connection.getFromLane()
        lane_id = lane.getID()
        if lane_id.startswith(":"):
            continue
        direction = _travel_direction(lane.getEdge())
        current = by_direction.get(direction)
        if current is not None and current.lane_id != lane_id:
            raise RuntimeError(f"{tls_id} has two {direction.value} approaches")
        by_direction[direction] = ApproachLane(lane_id, float(lane.getLength()))
    missing = [direction.value for direction in APPROACH_ORDER if direction not in by_direction]
    if missing:
        raise RuntimeError(f"{tls_id} is missing approaches: {', '.join(missing)}")
    return tuple(by_direction[direction] for direction in APPROACH_ORDER)


def neighbor_map(net_path: Path) -> dict[str, dict[Direction, str | None]]:
    """Neighbor junction in each compass direction, or None at the fringe.

    The direction is the way an outgoing edge travels. A0's northbound edge
    ends at A1, so A1 is A0's north neighbor.
    """

    net = _sumolib().net.readNet(str(net_path))
    found: dict[str, dict[Direction, str | None]] = {}
    for node in net.getNodes():
        if node.getType() != "traffic_light":
            continue
        reached: dict[Direction, str] = {}
        for edge in node.getOutgoing():
            dest = edge.getToNode()
            if dest.getType() != "traffic_light":
                continue
            direction = _travel_direction(edge)
            other = dest.getID()
            previous = reached.get(direction)
            if previous is not None and previous != other:
                raise RuntimeError(f"{node.getID()} has two {direction.value} neighbors")
            reached[direction] = other
        found[node.getID()] = {direction: reached.get(direction) for direction in APPROACH_ORDER}
    if not found:
        raise RuntimeError(f"no traffic lights in {net_path}")
    return found


def read_pressure(
    traci, movements: Mapping[GreenPhase, tuple[Movement, ...]]
) -> dict[GreenPhase, int]:
    """Upstream halting count minus downstream halting count, summed over the phase.

    Halting counts are vehicles slower than SUMO's halt speed. The difference
    is Varaiya's pressure. It is an integer queue, not the normalized feature
    the learning agent sees.
    """

    pressure: dict[GreenPhase, int] = {}
    for phase, moves in movements.items():
        total = 0
        for move in moves:
            total += int(traci.lane.getLastStepHaltingNumber(move.incoming))
            total -= int(traci.lane.getLastStepHaltingNumber(move.outgoing))
        pressure[phase] = total
    return pressure
