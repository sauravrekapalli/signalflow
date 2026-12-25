"""One hour of turning traffic in SUMO, with lights that can serve one road alone."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from signalflow.approach_lights import GREENS, RoadGreen, RoadLight, advance, phase_string
from signalflow.approach_policy import LEFT, RIGHT, STRAIGHT, CarView, StreetMap
from signalflow.domain import MAX_GREEN_S, MIN_GREEN_S, YELLOW_S, Departure
from signalflow.runner import _base_command, _traci_session
from signalflow.scenarios import GREEN_S, render_routes
from signalflow.sumo_home import binary
from signalflow.turning import PERFECT_DRIVERS, Drivers, HourScore, road_turns, score_hour

JUNCTION_RADIUS_M = 7.2  # what netconvert cuts off a street at a light
_TURN = {"r": RIGHT, "s": STRAIGHT, "l": LEFT}


class RoadController(Protocol):
    def requests(
        self, streets: StreetMap, cars: list[CarView], lights: dict[str, RoadLight]
    ) -> dict[str, RoadGreen]: ...


def run_hour(
    net_path: Path,
    vehicles: tuple[Departure, ...],
    controller: RoadController | None,
    work_dir: Path,
    *,
    seed: int,
    horizon_s: int,
    drivers: Drivers = PERFECT_DRIVERS,
) -> HourScore:
    """Without a controller, SUMO's own actuated program runs the lights under the same limits."""

    work_dir.mkdir(parents=True, exist_ok=True)
    routes_path, tripinfo_path = work_dir / "routes.rou.xml", work_dir / "tripinfo.xml"
    routes_path.write_text(render_routes(vehicles, drivers.sigma, drivers.speed_spread))
    command = _base_command(net_path, routes_path, horizon_s=horizon_s, seed=seed)
    command += ["--no-warnings", "true", "--tripinfo-output", str(tripinfo_path)]
    command += ["--tripinfo-output.write-unfinished", "true"]
    command += ["--tripinfo-output.write-undeparted", "true"]
    streets = StreetMap(net_path)
    if controller is None:
        program_path = work_dir / "actuated.add.xml"
        program_path.write_text(_actuated(streets.lights))
        command += ["--additional-files", str(program_path)]
    turns = {}
    if controller is not None:
        ways = road_turns(net_path)
        for car in vehicles:
            pairs = zip(car.edges, car.edges[1:], strict=False)
            turns[car.vehicle_id] = [_TURN[ways[a][b]] for a, b in pairs]
    lights = {light: RoadLight() for light in streets.lights}
    with _traci_session(command, work_dir) as traci:
        import traci.constants as tc

        read = (tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_ROUTE_INDEX)
        for _second in range(horizon_s):
            if controller is None:
                traci.simulationStep()
                continue
            for vehicle_id in traci.simulation.getDepartedIDList():
                traci.vehicle.subscribe(vehicle_id, read)
            cars = []
            for vehicle_id, values in traci.vehicle.getAllSubscriptionResults().items():
                lane, position, speed, passed = (values[name] for name in read)
                passed += lane.startswith(":")  # inside a junction the next light is one further
                ahead = turns[vehicle_id][passed:]
                cars.append(CarView(lane, position, speed, ahead[0] if ahead else STRAIGHT))
            asked = controller.requests(streets, cars, lights)
            for light, state in lights.items():
                traci.trafficlight.setRedYellowGreenState(light, phase_string(state))
            traci.simulationStep()
            lights = {light: advance(state, asked[light]) for light, state in lights.items()}
    return score_hour(tripinfo_path)


def _actuated(lights: tuple[str, ...]) -> str:
    phases = ""
    for green, following in (GREENS[:2], GREENS[1::-1]):
        serving = phase_string(RoadLight(green))
        ending = phase_string(RoadLight(green, following, YELLOW_S))
        limits = f'minDur="{MIN_GREEN_S}" maxDur="{MAX_GREEN_S}"'
        phases += f'<phase duration="{GREEN_S}" {limits} state="{serving}"/>'
        phases += f'<phase duration="{YELLOW_S}" state="{ending}"/>'
    logic = '<tlLogic id="{}" type="actuated" programID="actuated" offset="0">' + phases
    body = "\n".join(logic.format(light) + "</tlLogic>" for light in lights)
    return f"<additional>\n{body}\n</additional>\n"


def build_street_grid(
    columns_m: list[float],
    rows_m: list[float],
    dest: Path,
    streets_m: Mapping[str, float] | None = None,
) -> Path:
    """A grid whose blocks have different lengths, junction center to junction center.

    ``columns_m`` are the gaps from the west fringe to the east fringe, so
    three numbers are two columns of lights. ``rows_m`` run from south to north.
    ``streets_m`` gives single streets, by edge id, another length than the map
    shows, also from center to center.
    """

    xs = [sum(columns_m[:k]) for k in range(len(columns_m) + 1)]
    ys = [sum(rows_m[:k]) for k in range(len(rows_m) + 1)]
    columns, rows = len(xs) - 2, len(ys) - 2
    if columns < 1 or rows < 1 or min(*columns_m, *rows_m) < 30:
        raise ValueError("a street grid needs a light and blocks of at least 30 m")

    def name(c: int, r: int) -> str:
        if c in (0, columns + 1):
            return f"{'left' if c == 0 else 'right'}{r - 1}"
        if r in (0, rows + 1):
            return f"{'bottom' if r == 0 else 'top'}{c - 1}"
        return f"{chr(ord('A') + c - 1)}{r - 1}"

    places = [
        (c, r)
        for c in range(columns + 2)
        for r in range(rows + 2)
        if (c in (0, columns + 1)) + (r in (0, rows + 1)) < 2
    ]
    nodes = "".join(
        f'<node id="{name(c, r)}" x="{xs[c]:g}" y="{ys[r]:g}" '
        f'type="{"traffic_light" if 1 <= c <= columns and 1 <= r <= rows else "dead_end"}"/>\n'
        for c, r in places
    )

    def length(a: str, b: str) -> str:
        if a + b not in (streets_m or {}):
            return ""
        lights = sum(end[0].isupper() for end in (a, b))
        return f' length="{streets_m[a + b] - lights * JUNCTION_RADIUS_M:.2f}"'

    edges = "".join(
        f'<edge id="{a}{b}" from="{a}" to="{b}" numLanes="1" speed="13.89"{length(a, b)}/>\n'
        for c, r in places
        for d in ((c + 1, r), (c, r + 1))
        if d in places and (1 <= c <= columns or r == d[1]) and (1 <= r <= rows or c == d[0])
        for a, b in ((name(c, r), name(*d)), (name(*d), name(c, r)))
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    node_path, edge_path = dest.with_suffix(".nod.xml"), dest.with_suffix(".edg.xml")
    node_path.write_text(f"<nodes>\n{nodes}</nodes>\n")
    edge_path.write_text(f"<edges>\n{edges}</edges>\n")
    command = [binary("netconvert"), "-n", str(node_path), "-e", str(edge_path)]
    command += ["--tls.green.time", str(GREEN_S), "--tls.yellow.time", str(YELLOW_S)]
    command += ["--no-turnarounds", "true", "-o", str(dest)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip() or "netconvert failed")
    return dest
