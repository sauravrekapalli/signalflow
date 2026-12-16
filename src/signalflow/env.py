"""Gymnasium environment for one intersection, driven through TraCI.

Actions pick the next green. Yellow, min green, and max green are applied by
``signals.advance``, so an action cannot produce an illegal sequence.

``control=False`` does not touch the light. SUMO's static program runs, which
is the Milestone 1 fixed-time baseline. Lane reads do not change the trips.

This class rejects the 2x2. The multi-agent case is one of these observations
per junction, plus neighbor queues, held by the runner's per-id controller
loop. That wrapper is not built here.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from signalflow.domain import (
    DemandName,
    EvalSeed,
    GreenPhase,
    NetworkLayout,
    Scenario,
    Serving,
    SignalState,
    TrainSeed,
)
from signalflow.junctions import approach_lanes
from signalflow.metrics import parse_tripinfo
from signalflow.observe import N_APPROACHES, OBS_DIM, delay_reward, observation_vector, occupancy
from signalflow.runner import SumoFailed, _traci_session, open_episode
from signalflow.scenarios import OFFICIAL_HORIZON_S, OFFICIAL_INSERT_END_S
from signalflow.signals import advance, follow_program, phase_string

_TLS = "A0"


class SignalEnv(gym.Env):
    """Single-intersection signal. ``step`` advances ``decision_interval_s`` seconds."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario | None = None,
        *,
        decision_interval_s: int = 5,
        control: bool = True,
        work_dir: Path | None = None,
        demand_pool: tuple[TrainSeed, ...] | None = None,
        reward: str = "delta",
    ) -> None:
        super().__init__()
        if scenario is None:
            scenario = Scenario(
                layout=NetworkLayout.SINGLE,
                demand=DemandName.BALANCED,
                horizon_s=OFFICIAL_HORIZON_S,
                insert_end_s=OFFICIAL_INSERT_END_S,
            )
        if scenario.layout is not NetworkLayout.SINGLE:
            raise ValueError(
                "SignalEnv is one intersection. The 2x2 controllers already run per "
                "junction in the episode runner; a multi-agent env would wrap that."
            )
        if type(decision_interval_s) is not int or decision_interval_s < 1:
            raise ValueError("decision_interval_s must be a positive int")
        if demand_pool is not None:
            if len(demand_pool) == 0:
                raise ValueError("demand_pool must be non-empty")
            for item in demand_pool:
                if type(item) is not TrainSeed:
                    raise TypeError("demand_pool holds TrainSeed values")
        self._scenario = scenario
        self._decision_interval_s = decision_interval_s
        if reward not in ("delta", "level"):
            raise ValueError("reward must be 'delta' or 'level'")
        self._control = control
        self._demand_pool = demand_pool
        self._reward = reward
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.render_mode = None
        self._owned_dir: tempfile.TemporaryDirectory[str] | None = None
        if work_dir is None:
            self._owned_dir = tempfile.TemporaryDirectory(prefix="signalflow-env-")
            work_dir = Path(self._owned_dir.name)
        self._work_dir = work_dir
        self._session: Any = None
        self._traci: Any = None
        self._state: SignalState = Serving(GreenPhase.NS, 0)
        self._lanes: tuple[tuple[str, float], ...] = ()
        self._waiting = 0.0
        self._waiting_trace: list[float] = []
        self._time = 0
        self._last_ryg = ""
        self.approach_lane_ids: tuple[str, ...] = ()
        self.tripinfo_path = self._work_dir / "tripinfo.xml"
        self.demand_seed: TrainSeed | EvalSeed = TrainSeed(0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._close_sim()
        demand = resolve_demand(options, self._demand_pool, self.np_random)
        self.demand_seed = demand
        _net, tripinfo_path, command = open_episode(self._scenario, demand, self._work_dir)
        self.tripinfo_path = tripinfo_path
        lanes = approach_lanes(_net, _TLS)
        if len(lanes) != N_APPROACHES:
            raise RuntimeError(f"{_TLS} has {len(lanes)} approaches, expected {N_APPROACHES}")
        self._lanes = tuple((lane.lane_id, lane.length_m) for lane in lanes)
        self.approach_lane_ids = tuple(lane.lane_id for lane in lanes)
        self._session = _traci_session(command, self._work_dir)
        self._traci = self._session.__enter__()
        self._time = int(self._traci.simulation.getTime())
        if self._control:
            self._state = Serving(GreenPhase.NS, 0)
            self._last_ryg = phase_string(self._state)
        else:
            self._last_ryg = self._traci.trafficlight.getRedYellowGreenState(_TLS)
            self._state = follow_program(None, self._last_ryg)
        self._waiting = self._waiting_sum()
        self._waiting_trace = []
        return self._observe(), {"time_s": self._time, "ryg": self._last_ryg}

    def step(self, action: object) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._traci is None:
            raise RuntimeError("reset the environment before step")
        requested = _green_from_action(action)
        waiting_before = self._waiting
        for _ in range(self._decision_interval_s):
            if self._time >= self._scenario.horizon_s:
                break
            self._one_second(requested)
        waiting_after = self._waiting_sum()
        self._waiting = waiting_after
        self._waiting_trace.append(waiting_after)
        if self._reward == "delta":
            reward = delay_reward(waiting_before, waiting_after)
        else:
            # The level does not telescope, so a queue that sits there is penalized
            # on every decision. ``delta`` only pays when W changes.
            reward = -waiting_after
        truncated = self._time >= self._scenario.horizon_s
        info: dict[str, Any] = {"time_s": self._time, "ryg": self._last_ryg}
        observation = self._observe()
        if truncated:
            trips = self._finish()
            waiting_mean = sum(self._waiting_trace) / len(self._waiting_trace)
            info = {**info, "trips": trips, "waiting_mean": waiting_mean}
        return observation, reward, False, truncated, info

    def close(self) -> None:
        self._close_sim()
        if self._owned_dir is not None:
            self._owned_dir.cleanup()
            self._owned_dir = None

    def _one_second(self, requested: GreenPhase) -> None:
        if self._control:
            shown = phase_string(self._state)
            self._traci.trafficlight.setRedYellowGreenState(_TLS, shown)
            actual = self._traci.trafficlight.getRedYellowGreenState(_TLS)
            if actual != shown:
                raise RuntimeError(f"SUMO showed {actual}, expected {shown}")
            self._last_ryg = actual
            self._traci.simulationStep()
            self._state = advance(self._state, requested)
        else:
            # Read the string SUMO is about to show, step, then build the state
            # from the string that is showing afterwards. No set call.
            self._last_ryg = self._traci.trafficlight.getRedYellowGreenState(_TLS)
            self._traci.simulationStep()
            self._time = int(self._traci.simulation.getTime())
            self._state = follow_program(
                self._state,
                self._traci.trafficlight.getRedYellowGreenState(_TLS),
            )
            return
        self._time = int(self._traci.simulation.getTime())

    def _observe(self) -> np.ndarray:
        density = []
        queue = []
        for lane_id, length_m in self._lanes:
            vehicles = int(self._traci.lane.getLastStepVehicleNumber(lane_id))
            halting = int(self._traci.lane.getLastStepHaltingNumber(lane_id))
            density.append(occupancy(vehicles, length_m))
            queue.append(occupancy(halting, length_m))
        return observation_vector(self._state, tuple(density), tuple(queue))

    def _waiting_sum(self) -> float:
        return float(
            sum(self._traci.lane.getWaitingTime(lane_id) for lane_id, _length in self._lanes)
        )

    def _finish(self) -> tuple:
        self._close_sim()
        if not self.tripinfo_path.is_file():
            raise SumoFailed("SUMO did not write tripinfo")
        return parse_tripinfo(self.tripinfo_path)

    def _close_sim(self) -> None:
        session = self._session
        self._session = None
        self._traci = None
        if session is not None:
            session.__exit__(None, None, None)


def resolve_demand(
    options: dict[str, Any] | None,
    pool: tuple[TrainSeed, ...] | None,
    np_random: np.random.Generator,
) -> TrainSeed | EvalSeed:
    """Pick the departure seed for this reset.

    An explicit ``options["demand_seed"]`` wins. That is how evaluation pins a
    held-out seed. Otherwise a training pool is drawn from ``np_random``, which
    Gymnasium seeded on ``reset``. With no pool and no option, the seed is
    ``TrainSeed(0)``, including when ``check_env`` calls ``reset``.
    """

    if options is not None and "demand_seed" in options:
        candidate = options["demand_seed"]
        if type(candidate) is not TrainSeed and type(candidate) is not EvalSeed:
            raise TypeError("options['demand_seed'] must be a TrainSeed or an EvalSeed")
        return candidate
    if pool is not None:
        index = int(np_random.integers(len(pool)))
        return pool[index]
    return TrainSeed(0)


def _green_from_action(action: object) -> GreenPhase:
    if isinstance(action, np.ndarray):
        if action.shape != ():
            raise ValueError("action must be a scalar")
        action = action.item()
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise TypeError("action must be 0 (north-south) or 1 (east-west)")
    if action == 0:
        return GreenPhase.NS
    if action == 1:
        return GreenPhase.EW
    raise ValueError("action must be 0 (north-south) or 1 (east-west)")
