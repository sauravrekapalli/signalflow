"""One network for straight traffic on any street grid.

The grid policies of ``ppo_grid`` were trained on 200 m blocks. This network
was trained on random grids whose streets are 100 to 400 m long. Besides the
cars and lights that the grid policies see, it knows how far away the next
lights are, which cars still have to pass another light first, the lights two
junctions away, how many cars enter a street, and how long recent greens were.

A corridor is a straight road through the whole grid. Its lanes are numbered
from the entry: even lanes are streets, odd lanes cross a junction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from signalflow.approach_policy import CarView
from signalflow.controllers import FixedPlanController
from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    Changing,
    Departure,
    Direction,
    GreenPhase,
    Serving,
    SignalState,
)
from signalflow.runner import _base_command, _traci_session
from signalflow.scenarios import (
    MIN_GAP_M,
    VEHICLE_LENGTH_M,
    _sumolib,
    _travel_direction,
    render_routes,
)
from signalflow.signals import advance, other_phase, phase_string
from signalflow.turning import PERFECT_DRIVERS, Drivers, HourScore, score_hour

SPEED_LIMIT_M_S = 13.89
HALT_SPEED_M_S = 0.1
CELLS = 29  # one second of driving each, up to 400 m
STREET_CELLS = 14  # kept of the streets around a light
INPUTS = 247
FLOW_MEMORY_S = 180

_ROOM = (VEHICLE_LENGTH_M + MIN_GAP_M) / SPEED_LIMIT_M_S  # share of a cell one car takes
_TRAVEL = (Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST)
_DISTANCE_BINS = 13
_NO_CELLS = np.zeros(STREET_CELLS)


def _cells(distance_m: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Cars by distance. Each counts for the two nearest cell centers, in proportion."""

    at = np.maximum(distance_m / SPEED_LIMIT_M_S - 0.5, 0.0)
    near = at < CELLS
    at = at[near]
    weight = np.ones(len(at)) if weight is None else weight[near]
    cell = at.astype(int)
    part = at - cell
    total = np.bincount(
        np.concatenate([cell, cell + 1]),
        np.concatenate([weight * (1 - part), weight * part]),
        CELLS + 1,
    )
    return np.minimum(total[:CELLS] * _ROOM, 1.0)


def _distance_bins(metres: float) -> np.ndarray:
    at = np.clip((metres / SPEED_LIMIT_M_S - 6) / 2, 0, _DISTANCE_BINS - 1)
    return np.maximum(0.0, 1 - np.abs(np.arange(_DISTANCE_BINS) - at))


class Corridors:
    """The corridors of a street grid, read once from its network file."""

    def __init__(self, net_path: Path) -> None:
        net = _sumolib().net.readNet(str(net_path), withInternal=True)
        nodes = [node for node in net.getNodes() if node.getType() == "traffic_light"]
        self.lights = tuple(sorted(node.getID() for node in nodes))
        self.lanes: dict[str, tuple[int, int]] = {}  # lane id: corridor, lane number
        self.starts: list[np.ndarray] = []  # where each lane begins
        self.stops: list[np.ndarray] = []  # where each stop line is
        self.room: list[np.ndarray] = []  # cars that fit on the street before each stop line
        self.passed: list[tuple[str, ...]] = []  # the lights in driving order
        self.place: dict[tuple[str, Direction], tuple[int, int]] = {}
        entries = [
            edge
            for edge in net.getEdges(withInternal=False)
            if edge.getFromNode().getID() not in self.lights
        ]
        for corridor, edge in enumerate(sorted(entries, key=lambda item: item.getID())):
            travel = _travel_direction(edge)
            position, starts, stops, room, passed = 0.0, [], [], [], []
            while True:
                lane = edge.getLane(0)
                self.lanes[lane.getID()] = (corridor, len(starts))
                starts.append(position)
                position += lane.getLength()
                light = edge.getToNode().getID()
                if light not in self.lights:
                    break
                stops.append(position)
                room.append(lane.getLength() / (VEHICLE_LENGTH_M + MIN_GAP_M))
                self.place[light, travel] = (corridor, len(passed))
                passed.append(light)
                (straight,) = (c for c in lane.getOutgoing() if c.getDirection() == "s")
                inside = straight.getViaLaneID()
                self.lanes[inside] = (corridor, len(starts))
                starts.append(position)
                position += net.getLane(inside).getLength()
                edge = straight.getTo()
            self.starts.append(np.array(starts))
            self.stops.append(np.array(stops))
            self.room.append(np.array(room))
            self.passed.append(tuple(passed))


class Memory:
    """What a light has to remember: recent flow into every street, and the last greens."""

    def __init__(self, corridors: Corridors) -> None:
        self._corridors = corridors
        self._lane_of: dict[str, int] = {}
        self.flow = [np.zeros(len(stops) + 1) for stops in corridors.stops]
        self.last_green_s = {
            light: {GreenPhase.NS: 0, GreenPhase.EW: 0} for light in corridors.lights
        }

    def see_cars(self, lanes: dict[str, str]) -> None:
        """Call once a second with every car's lane."""

        entered = [np.zeros_like(flow) for flow in self.flow]
        now = {}
        for car, lane_id in lanes.items():
            corridor, lane = self._corridors.lanes[lane_id]
            for crossed in range(self._lane_of.get(car, -1) + 1, lane + 1):
                if crossed % 2 == 0:
                    entered[corridor][crossed // 2] += 1
            now[car] = lane
        self._lane_of = now
        for flow, new in zip(self.flow, entered, strict=True):
            flow += (new - flow) / FLOW_MEMORY_S

    def see_change(self, light: str, before: SignalState, after: SignalState) -> None:
        if isinstance(before, Serving) and isinstance(after, Changing):
            self.last_green_s[light][before.phase] = before.elapsed_s + 1


class StreetNet(nn.Module):
    """How much each light wants to end its green. One encoder reads all four approaches."""

    def __init__(self, encoder: int = 128, head: int = 128) -> None:
        super().__init__()
        self.sizes = (encoder, head)
        self.a = nn.Linear(INPUTS, encoder)
        self.b = nn.Linear(encoder, encoder)
        self.c = nn.Linear(2 * encoder + 3, head)
        self.o = nn.Linear(head, 1, bias=False)

    def forward(self, inputs: torch.Tensor, east_west: torch.Tensor, light: torch.Tensor):
        """``inputs`` is ``(lights, 4, INPUTS)``, approaches in north, east, south, west order."""

        read = torch.tanh(self.b(torch.tanh(self.a(inputs))))
        ns, ew = read[:, 0] + read[:, 2], read[:, 1] + read[:, 3]
        served = torch.where(east_west[:, None], ew, ns)
        waiting = torch.where(east_west[:, None], ns, ew)
        return self.o(torch.tanh(self.c(torch.cat([served, waiting, light], 1)))).squeeze(1)


class StreetPolicy:
    """Ends a green when the network's answer is positive. Asked once a second."""

    def __init__(self, net: StreetNet) -> None:
        self.net = net.eval()

    @classmethod
    def load(cls, path: Path) -> StreetPolicy:
        saved = torch.load(path, weights_only=True)
        net = StreetNet(*saved["sizes"])
        net.load_state_dict(saved["net"])
        return cls(net)

    def initial_state(self, light: str) -> SignalState:
        return Serving(GreenPhase.NS, 0)

    def save(self, path: Path) -> None:
        net = {name: value.clone() for name, value in self.net.state_dict().items()}
        torch.save({"sizes": self.net.sizes, "net": net}, path)

    def requests(
        self,
        corridors: Corridors,
        cars: list[CarView],
        states: dict[str, SignalState],
        memory: Memory,
    ) -> dict[str, GreenPhase]:
        asked, free = {}, []
        for light, state in states.items():
            serving = isinstance(state, Serving)
            asked[light] = state.phase if serving else state.destination
            if serving and state.elapsed_s + 1 >= MIN_GREEN_S:
                free.append(light)
        if free:
            seen = _look(corridors, cars)
            inputs = np.stack([_observe(corridors, seen, states, memory, j) for j in free])
            ew = torch.tensor([states[j].phase is GreenPhase.EW for j in free])
            own = [[1.0, 0.0, states[j].elapsed_s / MAX_GREEN_S] for j in free]
            with torch.no_grad():
                answers = self.net(torch.from_numpy(inputs).float(), ew, torch.tensor(own))
            for light, answer in zip(free, answers.tolist(), strict=True):
                if answer > 0:
                    asked[light] = other_phase(states[light].phase)
        return asked


def _look(corridors: Corridors, cars: list[CarView]) -> dict[tuple[int, int], tuple]:
    """For every stop line, the cars before and after it. All lights share one look."""

    rows: list[list[tuple[float, float, int]]] = [[] for _ in corridors.stops]
    for car in cars:
        corridor, lane = corridors.lanes[car.lane]
        start = corridors.starts[corridor][lane]
        rows[corridor].append((start + car.position_m, car.speed_m_s, lane))
    seen = {}
    for corridor, stops in enumerate(corridors.stops):
        position, speed, lane = np.array(rows[corridor]).reshape(-1, 3).T
        following = (lane.astype(int) + 1) // 2  # the next light of each car
        slow = 1 - speed / SPEED_LIMIT_M_S
        for k, stop in enumerate(stops):
            here, feeding = following == k, following == k - 1
            near = here | feeding
            distance = stop - position
            street = here & (lane % 2 == 0)
            stopped = street & (speed < HALT_SPEED_M_S)
            room = corridors.room[corridor][k]
            seen[corridor, k] = (
                _cells(distance[near]),
                _cells(distance[near], slow[near]),
                _cells(distance[feeding]),
                _cells(distance[feeding], slow[feeding]),
                [min(1.0, street.sum() / room), min(1.0, stopped.sum() / room)],
                _cells(-distance[following > k + 1]),
            )
    return seen


def _signal(state: SignalState, axis: GreenPhase) -> list[float]:
    """A light as the drivers of this street see it: ours, not ours, yellow, seconds of green."""

    if isinstance(state, Changing):
        return [float(state.origin is axis), float(state.origin is not axis), 1.0, 0.0]
    ours = state.phase is axis
    return [float(ours), float(not ours), 0.0, state.elapsed_s / MAX_GREEN_S]


def _observe(corridors, seen, states, memory, light: str) -> np.ndarray:
    return np.stack(
        [_approach(corridors, seen, states, memory, light, side) for side in range(len(_TRAVEL))]
    )


def _approach(corridors, seen, states, memory, light: str, side: int) -> np.ndarray:
    corridor, k = corridors.place[light, _TRAVEL[side]]
    stops, passed = corridors.stops[corridor], corridors.passed[corridor]
    axis = GreenPhase.EW if side % 2 else GreenPhase.NS

    def at(steps: int) -> str | None:
        return passed[k + steps] if 0 <= k + steps < len(passed) else None

    def signal(steps: int) -> list[float]:
        other = at(steps)
        return [0.0] * 4 if other is None else _signal(states[other], axis)

    def gap(steps: int) -> float:
        return 0.0 if at(steps) is None else abs(stops[k + steps] - stops[k])

    def crossing(steps: int) -> np.ndarray:
        if at(steps) is None:
            return _NO_CELLS
        sides = (_TRAVEL[(side + 1) % 4], _TRAVEL[(side + 3) % 4])
        return sum(seen[corridors.place[at(steps), s]][0][:STREET_CELLS] for s in sides)

    def greens(steps: int) -> list[float]:
        if at(steps) is None:
            return [0.0, 0.0]
        last = memory.last_green_s[at(steps)]
        return [last[axis] / MAX_GREEN_S, last[other_phase(axis)] / MAX_GREEN_S]

    cars, slow, feeding, feeding_slow, filled, beyond = seen[corridor, k]
    ahead = _NO_CELLS if at(1) is None else seen[corridor, k + 1][0][:STREET_CELLS]
    before_m = gap(-1) if k else stops[0]
    row = [
        *(cars, filled, signal(1), signal(-1), ahead, crossing(1), crossing(-1), slow),
        *(feeding, feeding_slow, [before_m / 400, gap(1) / 400], _distance_bins(before_m)),
        np.zeros(_DISTANCE_BINS) if at(1) is None else _distance_bins(gap(1)),
        *(beyond, signal(2), [gap(2) / 400], signal(-2), [gap(-2) / 400]),
        5 * memory.flow[corridor][[k, 0]],
        *(greens(steps) for steps in (0, 1, -1, 2, -2)),
    ]
    return np.concatenate(row)


def run_street_hour(
    net_path: Path,
    vehicles: tuple[Departure, ...],
    controller: StreetPolicy | FixedPlanController,
    work_dir: Path,
    *,
    seed: int,
    horizon_s: int,
    drivers: Drivers = PERFECT_DRIVERS,
) -> HourScore:
    """One hour in SUMO. The delay counts every car, as in ``turning``."""

    work_dir.mkdir(parents=True, exist_ok=True)
    routes_path, tripinfo_path = work_dir / "routes.rou.xml", work_dir / "tripinfo.xml"
    routes_path.write_text(render_routes(vehicles, drivers.sigma, drivers.speed_spread))
    command = _base_command(net_path, routes_path, horizon_s=horizon_s, seed=seed)
    command += ["--no-warnings", "true", "--tripinfo-output", str(tripinfo_path)]
    command += ["--tripinfo-output.write-unfinished", "true"]
    command += ["--tripinfo-output.write-undeparted", "true"]
    corridors = Corridors(net_path)
    memory = Memory(corridors)
    states = {light: controller.initial_state(light) for light in corridors.lights}
    with _traci_session(command, work_dir) as traci:
        import traci.constants as tc

        read = (tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED)
        for second in range(horizon_s):
            for vehicle_id in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(vehicle_id, read)
            shown = traci.vehicle.getAllSubscriptionResults()
            memory.see_cars({car: values[tc.VAR_LANE_ID] for car, values in shown.items()})
            cars = [CarView(*(values[name] for name in read), turn=1) for values in shown.values()]
            if isinstance(controller, StreetPolicy):
                asked = controller.requests(corridors, cars, states, memory)
            else:
                asked = {j: controller.request(second, j, states[j], {}) for j in states}
            for light, state in states.items():
                traci.trafficlight.setRedYellowGreenState(light, phase_string(state))
            traci.simulationStep()
            following = {light: advance(state, asked[light]) for light, state in states.items()}
            for light, state in states.items():
                memory.see_change(light, state, following[light])
            states = following
    return score_hour(tripinfo_path)
