"""Step a scenario under a controller.

The static runner never calls ``setRedYellowGreenState``. This one does, once
per junction per second, after the state machine has chosen a legal string.
Setting the string every second is what keeps SUMO's built-in program from
taking the light back at the next phase boundary.
"""

from __future__ import annotations

from pathlib import Path

from signalflow.controllers import SignalController
from signalflow.domain import (
    MIN_GREEN_S,
    DemandName,
    EvalSeed,
    NetworkLayout,
    Scenario,
    SignalState,
    TrainSeed,
    Trip,
)
from signalflow.junctions import read_pressure, through_movements
from signalflow.metrics import parse_tripinfo
from signalflow.runner import SumoFailed, _traci_session, open_episode
from signalflow.signals import advance, phase_string


def run_controlled(
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
    work_dir: Path,
    controller: SignalController,
) -> tuple[Trip, ...]:
    trips, _shown = _simulate(scenario, seed, work_dir, controller)
    return trips


def signal_trace(
    controller: SignalController,
    layout: NetworkLayout,
    seconds: int,
    work_dir: Path,
    min_green_s: int = MIN_GREEN_S,
) -> dict[str, tuple[str, ...]]:
    """What each light showed, with no demand. Used to check the schedule on SUMO."""

    scenario = Scenario(
        layout=layout,
        demand=DemandName.BALANCED,
        horizon_s=seconds,
        insert_end_s=0,
        min_green_s=min_green_s,
    )
    _trips, shown = _simulate(scenario, TrainSeed(0), work_dir, controller)
    return shown


def _simulate(
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
    work_dir: Path,
    controller: SignalController,
) -> tuple[tuple[Trip, ...], dict[str, tuple[str, ...]]]:
    net_path, tripinfo_path, command = open_episode(scenario, seed, work_dir)
    movements = through_movements(net_path)
    shown: dict[str, list[str]] = {}
    with _traci_session(command, work_dir) as traci:
        tls_ids = tuple(sorted(traci.trafficlight.getIDList()))
        if tuple(sorted(movements)) != tls_ids:
            raise RuntimeError("movement map does not match the live signals")
        states: dict[str, SignalState] = {
            tls_id: controller.initial_state(tls_id) for tls_id in tls_ids
        }
        shown = {tls_id: [] for tls_id in tls_ids}
        while float(traci.simulation.getTime()) < scenario.horizon_s:
            time_s = int(traci.simulation.getTime())
            for tls_id in tls_ids:
                string = phase_string(states[tls_id])
                traci.trafficlight.setRedYellowGreenState(tls_id, string)
                actual = traci.trafficlight.getRedYellowGreenState(tls_id)
                if actual != string:
                    raise RuntimeError(f"{tls_id} showed {actual}, expected {string}")
                shown[tls_id].append(actual)
            pressures = {
                tls_id: read_pressure(traci, movements[tls_id]) if controller.reads_pressure else {}
                for tls_id in tls_ids
            }
            for tls_id in tls_ids:
                requested = controller.request(time_s, tls_id, states[tls_id], pressures[tls_id])
                states[tls_id] = advance(states[tls_id], requested, scenario.min_green_s)
            traci.simulationStep()
    if not tripinfo_path.is_file():
        raise SumoFailed("SUMO did not write tripinfo")
    return parse_tripinfo(tripinfo_path), {tls_id: tuple(rows) for tls_id, rows in shown.items()}
