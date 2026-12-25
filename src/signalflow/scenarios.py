"""Networks, straight-through corridors, and seeded vehicle departures."""

from __future__ import annotations

import random
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from signalflow.domain import (
    MIN_GREEN_S,
    SHORT_MIN_GREEN_S,
    YELLOW_S,
    Corridor,
    DemandName,
    Departure,
    Direction,
    EvalSeed,
    NetworkLayout,
    Scenario,
    TrainSeed,
)
from signalflow.sumo_home import binary, load_sumo_tools

OFFICIAL_HORIZON_S = 3600
OFFICIAL_INSERT_END_S = 3300
EDGE_LENGTH_M = 200
GREEN_S = 30
# Passenger car length and gap. Capacity of a lane is length / (length + gap).
# The observation uses the same pair, so the density scale cannot drift from
# the vehicles we insert.
VEHICLE_LENGTH_M = 5.0
MIN_GAP_M = 2.5

# One Bernoulli trial per second on each incoming road.
# 0.08 vehicles/s is 288 vehicles/hour. A single lane with 30 s of green in a
# 68 s cycle can serve on the order of 1800 * 30/68 ≈ 790 vehicles/hour, using
# a textbook saturation flow of 1800 vehicles/hour/lane. 288 sits under that.
BALANCED_PROBABILITY = 0.08
RUSH_EW_PROBABILITY = 0.20
RUSH_NS_PROBABILITY = 0.04

# SUMO's default drivers: how much they dawdle, and the spread of the speeds they want.
SUMO_SIGMA = 0.5
SUMO_SPEED_DEV = 0.1

_VTYPE = (
    '<vType id="car" accel="2.6" decel="4.5" sigma="{sigma:g}" speedDev="{speed_dev:g}" '
    f'length="{VEHICLE_LENGTH_M:g}" minGap="{MIN_GAP_M:g}" maxSpeed="13.89"/>'
)


def probability(demand: DemandName, direction: Direction) -> float:
    if demand is DemandName.BALANCED:
        return BALANCED_PROBABILITY
    if demand is DemandName.RUSH_EW:
        if direction in (Direction.EAST, Direction.WEST):
            return RUSH_EW_PROBABILITY
        return RUSH_NS_PROBABILITY
    if demand is DemandName.RUSH_NS:
        if direction in (Direction.NORTH, Direction.SOUTH):
            return RUSH_EW_PROBABILITY
        return RUSH_NS_PROBABILITY
    raise AssertionError(demand)


def demand_periods(
    demand: DemandName, insert_end_s: int
) -> tuple[tuple[int, int, DemandName], ...]:
    """``(start, end, demand)`` for each stretch of constant rates."""

    if demand is not DemandName.SHIFTING:
        return ((0, insert_end_s, demand),)
    first, second = insert_end_s // 3, 2 * insert_end_s // 3
    return (
        (0, first, DemandName.RUSH_EW),
        (first, second, DemandName.BALANCED),
        (second, insert_end_s, DemandName.RUSH_NS),
    )


def rate_rows(scenario: Scenario) -> list[dict[str, Any]]:
    """Arrival rates for the experiment hash. A period is named only when there are several."""

    periods = demand_periods(scenario.demand, scenario.insert_end_s)
    rows = []
    for start_s, end_s, demand in periods:
        for direction in Direction:
            row: dict[str, Any] = {
                "direction": direction.value,
                "probability": probability(demand, direction),
            }
            if len(periods) > 1:
                row |= {"start_s": start_s, "end_s": end_s}
            rows.append(row)
    return rows


def scenario(
    layout: NetworkLayout,
    demand: DemandName,
    *,
    horizon_s: int = OFFICIAL_HORIZON_S,
    insert_end_s: int = OFFICIAL_INSERT_END_S,
    min_green_s: int = MIN_GREEN_S,
) -> Scenario:
    return Scenario(
        layout=layout,
        demand=demand,
        horizon_s=horizon_s,
        insert_end_s=insert_end_s,
        min_green_s=min_green_s,
    )


def official_scenarios() -> tuple[Scenario, ...]:
    layouts = (NetworkLayout.SINGLE, NetworkLayout.GRID_2X2, NetworkLayout.GRID_3X3)
    demands = (DemandName.BALANCED, DemandName.RUSH_EW)
    return tuple(scenario(layout, demand) for layout in layouts for demand in demands)


def grid_scenarios() -> tuple[Scenario, ...]:
    """Official scenarios whose layout is a multi-junction grid."""

    return tuple(spec for spec in official_scenarios() if spec.layout.is_grid)


def single_scenarios() -> tuple[Scenario, ...]:
    """The two one-signal scenarios. PPO trains on these and not on the grid."""

    return tuple(spec for spec in official_scenarios() if spec.layout is NetworkLayout.SINGLE)


def shifting_scenarios() -> tuple[Scenario, ...]:
    """Grids whose demand changes during the hour. Kept apart from the official table."""

    layouts = (NetworkLayout.GRID_2X2, NetworkLayout.GRID_3X3)
    return tuple(scenario(layout, DemandName.SHIFTING) for layout in layouts)


def short_green_scenarios() -> tuple[Scenario, ...]:
    """The grids again, for the version in which a green may end after 7 s."""

    return tuple(
        scenario(spec.layout, spec.demand, min_green_s=SHORT_MIN_GREEN_S)
        for spec in grid_scenarios() + shifting_scenarios()
    )


def imperfect_driver_scenarios() -> tuple[Scenario, ...]:
    """Both versions of the grids with SUMO's default drivers."""

    specs = grid_scenarios() + shifting_scenarios() + short_green_scenarios()
    return tuple(replace(spec, imperfect_drivers=True) for spec in specs)


def scenario_by_name(name: str) -> Scenario:
    specs = (
        official_scenarios()
        + shifting_scenarios()
        + short_green_scenarios()
        + imperfect_driver_scenarios()
    )
    for spec in specs:
        if spec.name == name:
            return spec
    known = ", ".join(spec.name for spec in specs)
    raise ValueError(f"unknown scenario {name!r}; expected one of {known}")


def junction_ids(layout: NetworkLayout) -> tuple[str, ...]:
    columns, rows = layout.grid_size
    names = [chr(ord("A") + column) for column in range(columns)]
    return tuple(f"{name}{row}" for name in names for row in range(rows))


def build_network(layout: NetworkLayout, dest: Path) -> Path:
    """Write a grid network whose junctions run a static 30 s / 4 s program."""

    load_sumo_tools()
    dest.parent.mkdir(parents=True, exist_ok=True)
    columns, rows = layout.grid_size
    command = [
        binary("netgenerate"),
        "--grid",
        "--grid.x-number",
        str(columns),
        "--grid.y-number",
        str(rows),
        "--grid.length",
        str(EDGE_LENGTH_M),
        "--grid.attach-length",
        str(EDGE_LENGTH_M),
        "--default.lanenumber",
        "1",
        "--tls.set",
        ",".join(junction_ids(layout)),
        "--tls.green.time",
        str(GREEN_S),
        "--tls.yellow.time",
        str(YELLOW_S),
        "--no-turnarounds",
        "true",
        "--output-file",
        str(dest),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "netgenerate failed")
    return dest


def road_lane_count(net_path: Path) -> int:
    sumolib = _sumolib()
    net = sumolib.net.readNet(str(net_path))
    return sum(edge.getLaneNumber() for edge in net.getEdges())


def corridors(net_path: Path) -> tuple[Corridor, ...]:
    """Pair each fringe entrance with the straight exit on the same road."""

    sumolib = _sumolib()
    net = sumolib.net.readNet(str(net_path))
    found: list[Corridor] = []
    for edge in net.getEdges():
        if edge.getFromNode().getType() != "dead_end":
            continue
        direction = _travel_direction(edge)
        exit_edge = _straight_exit(net, edge, direction)
        path, _cost = net.getShortestPath(edge, exit_edge)
        if not path:
            raise RuntimeError(f"no route from {edge.getID()} to {exit_edge.getID()}")
        found.append(
            Corridor(
                direction=direction,
                entry_edge=edge.getID(),
                edges=tuple(item.getID() for item in path),
            )
        )
    return tuple(sorted(found, key=lambda item: (item.direction.value, item.entry_edge)))


def bernoulli_seconds(
    probability_per_second: float,
    start_s: int,
    end_s: int,
    rng: random.Random,
) -> tuple[int, ...]:
    """One independent trial at each whole second in ``[start_s, end_s)``."""

    if not 0.0 <= probability_per_second <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    return tuple(
        second for second in range(start_s, end_s) if rng.random() < probability_per_second
    )


def departures(
    roads: tuple[Corridor, ...],
    demand: DemandName,
    seed: TrainSeed | EvalSeed,
    insert_end_s: int,
) -> tuple[Departure, ...]:
    """Draw departures from one RNG stream.

    Corridors are consumed in ``(direction, entry_edge)`` order. Each corridor
    draws seconds ``0 .. insert_end_s-1`` before the next corridor draws.
    """

    rng = random.Random(seed.value)
    drawn: list[tuple[int, Corridor]] = []
    for road in sorted(roads, key=lambda item: (item.direction.value, item.entry_edge)):
        for start_s, end_s, period in demand_periods(demand, insert_end_s):
            chance = probability(period, road.direction)
            for second in bernoulli_seconds(chance, start_s, end_s, rng):
                drawn.append((second, road))
    drawn.sort(key=lambda item: (item[0], item[1].entry_edge))
    per_edge: dict[str, int] = {}
    vehicles: list[Departure] = []
    for second, road in drawn:
        index = per_edge.get(road.entry_edge, 0)
        per_edge[road.entry_edge] = index + 1
        vehicles.append(
            Departure(
                depart_s=second,
                direction=road.direction,
                entry_edge=road.entry_edge,
                edges=road.edges,
                vehicle_id=f"{road.direction.value}-{road.entry_edge}-{index}",
            )
        )
    return tuple(vehicles)


def render_routes(
    vehicles: tuple[Departure, ...], sigma: float = 0.0, speed_dev: float = 0.0
) -> str:
    vehicle_type = _VTYPE.format(sigma=sigma, speed_dev=speed_dev)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>", f"  {vehicle_type}"]
    for vehicle in vehicles:
        edges = " ".join(vehicle.edges)
        lines.append(
            f'  <vehicle id="{escape(vehicle.vehicle_id)}" type="car" '
            f'depart="{vehicle.depart_s}" departLane="best" departSpeed="max">'
        )
        lines.append(f'    <route edges="{escape(edges)}"/>')
        lines.append("  </vehicle>")
    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def write_routes(
    roads: tuple[Corridor, ...],
    demand: DemandName,
    seed: TrainSeed | EvalSeed,
    insert_end_s: int,
    dest: Path,
    imperfect_drivers: bool = False,
) -> tuple[Departure, ...]:
    vehicles = departures(roads, demand, seed, insert_end_s)
    drivers = (SUMO_SIGMA, SUMO_SPEED_DEV) if imperfect_drivers else (0.0, 0.0)
    dest.write_text(render_routes(vehicles, *drivers))
    return vehicles


def _sumolib():
    load_sumo_tools()
    import sumolib

    return sumolib


def _travel_direction(edge) -> Direction:
    from_x, from_y = edge.getFromNode().getCoord()
    to_x, to_y = edge.getToNode().getCoord()
    dx = to_x - from_x
    dy = to_y - from_y
    if abs(dx) >= abs(dy):
        return Direction.EAST if dx > 0 else Direction.WEST
    return Direction.NORTH if dy > 0 else Direction.SOUTH


def _straight_exit(net, entry, direction: Direction):
    to_x, to_y = entry.getToNode().getCoord()
    matches = []
    for candidate in net.getEdges():
        if candidate.getToNode().getType() != "dead_end":
            continue
        origin_x, origin_y = candidate.getFromNode().getCoord()
        dest_x, dest_y = candidate.getToNode().getCoord()
        dx = dest_x - origin_x
        dy = dest_y - origin_y
        same_line = (
            (direction is Direction.EAST and dx > 0 and abs(origin_y - to_y) < 1e-6)
            or (direction is Direction.WEST and dx < 0 and abs(origin_y - to_y) < 1e-6)
            or (direction is Direction.NORTH and dy > 0 and abs(origin_x - to_x) < 1e-6)
            or (direction is Direction.SOUTH and dy < 0 and abs(origin_x - to_x) < 1e-6)
        )
        if same_line:
            matches.append(candidate)
    if len(matches) != 1:
        ids = [edge.getID() for edge in matches]
        raise RuntimeError(f"expected one straight exit from {entry.getID()}, found {ids}")
    return matches[0]
