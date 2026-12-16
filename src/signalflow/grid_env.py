"""Parallel environment for the four intersections of the 2x2.

The step API is the PettingZoo parallel shape: one dict per agents, rewards,
terminations, and truncations. PettingZoo is not imported. Every agent acts
on the same 5 s boundary. Yellow, min green, and max green are still
``signals.advance``, so an action cannot produce an illegal light.

The reward is local. Agent ``i`` is paid ``-(W_i,t - W_i,t-1)`` on its own
incoming lanes, the same delta the single-intersection env uses. The four
lane sets are disjoint, so the sum of the four rewards is the change in
waiting time over every approach. A global reward, or a mix, would pay an
agent for a queue it does not control and would no longer be the single
change between the shared policy and the neighbor policy.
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
from signalflow.env import _green_from_action, resolve_demand
from signalflow.junctions import compass_approaches, neighbor_map
from signalflow.metrics import parse_tripinfo
from signalflow.observe import (
    APPROACH_ORDER,
    GRID_OBS_DIM,
    OBS_DIM,
    QUEUE_START,
    delay_reward,
    neighbor_observation,
    observation_vector,
    occupancy,
)
from signalflow.runner import SumoFailed, _traci_session, open_episode
from signalflow.scenarios import OFFICIAL_HORIZON_S, OFFICIAL_INSERT_END_S, junction_ids
from signalflow.signals import advance, phase_string


class GridEnv(gym.Env):
    """Four signals, one SUMO process. ``step`` takes a dict of actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario | None = None,
        *,
        decision_interval_s: int = 5,
        neighbors: bool = False,
        work_dir: Path | None = None,
        demand_pool: tuple[TrainSeed, ...] | None = None,
    ) -> None:
        super().__init__()
        if scenario is None:
            scenario = Scenario(
                layout=NetworkLayout.GRID_2X2,
                demand=DemandName.BALANCED,
                horizon_s=OFFICIAL_HORIZON_S,
                insert_end_s=OFFICIAL_INSERT_END_S,
            )
        if scenario.layout is not NetworkLayout.GRID_2X2:
            raise ValueError("GridEnv is the 2x2. One intersection is SignalEnv.")
        if type(decision_interval_s) is not int or decision_interval_s < 1:
            raise ValueError("decision_interval_s must be a positive int")
        if type(neighbors) is not bool:
            raise TypeError("neighbors must be a bool")
        if demand_pool is not None:
            if len(demand_pool) == 0:
                raise ValueError("demand_pool must be non-empty")
            for item in demand_pool:
                if type(item) is not TrainSeed:
                    raise TypeError("demand_pool holds TrainSeed values")
        self._scenario = scenario
        self._decision_interval_s = decision_interval_s
        self._neighbors = neighbors
        self._demand_pool = demand_pool
        self.possible_agents = junction_ids(NetworkLayout.GRID_2X2)
        self.agents = self.possible_agents
        self._obs_dim = GRID_OBS_DIM if neighbors else OBS_DIM
        box = spaces.Box(low=0.0, high=1.0, shape=(self._obs_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict({agent: box for agent in self.agents})
        self.action_space = spaces.Dict({agent: spaces.Discrete(2) for agent in self.agents})
        self.render_mode = None
        self._owned_dir: tempfile.TemporaryDirectory[str] | None = None
        if work_dir is None:
            self._owned_dir = tempfile.TemporaryDirectory(prefix="signalflow-grid-")
            work_dir = Path(self._owned_dir.name)
        self._work_dir = work_dir
        self._session: Any = None
        self._traci: Any = None
        self._states: dict[str, SignalState] = {}
        self._lanes: dict[str, tuple[tuple[str, float], ...]] = {}
        self._neighbor_of: dict[str, dict[Any, str | None]] = {}
        self._waiting: dict[str, float] = {}
        self._waiting_trace: dict[str, list[float]] = {}
        self._time = 0
        self.approach_lane_ids: dict[str, tuple[str, ...]] = {}
        self.tripinfo_path = self._work_dir / "tripinfo.xml"
        self.demand_seed: TrainSeed | EvalSeed = TrainSeed(0)

    @property
    def neighbors(self) -> bool:
        return self._neighbors

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        self._close_sim()
        demand = resolve_demand(options, self._demand_pool, self.np_random)
        self.demand_seed = demand
        net_path, tripinfo_path, command = open_episode(self._scenario, demand, self._work_dir)
        self.tripinfo_path = tripinfo_path
        self._neighbor_of = neighbor_map(net_path)
        self._lanes = {}
        self.approach_lane_ids = {}
        for agent in self.agents:
            lanes = compass_approaches(net_path, agent)
            self._lanes[agent] = tuple((lane.lane_id, lane.length_m) for lane in lanes)
            self.approach_lane_ids[agent] = tuple(lane.lane_id for lane in lanes)
        self._session = _traci_session(command, self._work_dir)
        self._traci = self._session.__enter__()
        live = tuple(sorted(self._traci.trafficlight.getIDList()))
        if live != tuple(sorted(self.agents)):
            raise RuntimeError(f"live signals {live} do not match {self.agents}")
        self._time = int(self._traci.simulation.getTime())
        self._states = {agent: Serving(GreenPhase.NS, 0) for agent in self.agents}
        for agent, state in self._states.items():
            shown = phase_string(state)
            self._traci.trafficlight.setRedYellowGreenState(agent, shown)
        self._waiting = {agent: self._waiting_sum(agent) for agent in self.agents}
        self._waiting_trace = {agent: [] for agent in self.agents}
        return self._observations(), self._info()

    def step(
        self, actions: dict[str, object]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, Any],
    ]:
        if self._traci is None:
            raise RuntimeError("reset the environment before step")
        if set(actions) != set(self.agents):
            raise ValueError("step needs one action for every intersection")
        requested = {agent: _green_from_action(actions[agent]) for agent in self.agents}
        waiting_before = dict(self._waiting)
        for _ in range(self._decision_interval_s):
            if self._time >= self._scenario.horizon_s:
                break
            self._one_second(requested)
        rewards: dict[str, float] = {}
        for agent in self.agents:
            waiting_after = self._waiting_sum(agent)
            self._waiting[agent] = waiting_after
            self._waiting_trace[agent].append(waiting_after)
            rewards[agent] = delay_reward(waiting_before[agent], waiting_after)
        truncated = self._time >= self._scenario.horizon_s
        observations = self._observations()
        info = self._info()
        if truncated:
            trips = self._finish()
            for agent in self.agents:
                trace = self._waiting_trace[agent]
                info[agent]["trips"] = trips
                info[agent]["waiting_mean"] = sum(trace) / len(trace)
        terminations = {agent: False for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        return observations, rewards, terminations, truncations, info

    def close(self) -> None:
        self._close_sim()
        if self._owned_dir is not None:
            self._owned_dir.cleanup()
            self._owned_dir = None

    def _one_second(self, requested: dict[str, GreenPhase]) -> None:
        shown = {agent: phase_string(self._states[agent]) for agent in self.agents}
        for agent, string in shown.items():
            self._traci.trafficlight.setRedYellowGreenState(agent, string)
            actual = self._traci.trafficlight.getRedYellowGreenState(agent)
            if actual != string:
                raise RuntimeError(f"{agent} showed {actual}, expected {string}")
        self._traci.simulationStep()
        for agent in self.agents:
            self._states[agent] = advance(self._states[agent], requested[agent])
        self._time = int(self._traci.simulation.getTime())

    def _observations(self) -> dict[str, np.ndarray]:
        local: dict[str, np.ndarray] = {}
        queues: dict[str, tuple[float, ...]] = {}
        for agent in self.agents:
            vector, queue = self._local(agent)
            local[agent] = vector
            queues[agent] = queue
        if not self._neighbors:
            return local
        observed: dict[str, np.ndarray] = {}
        for agent in self.agents:
            slots = []
            for direction in APPROACH_ORDER:
                other = self._neighbor_of[agent][direction]
                slots.append(None if other is None else queues[other])
            observed[agent] = neighbor_observation(local[agent], tuple(slots))
        return observed

    def _local(self, agent: str) -> tuple[np.ndarray, tuple[float, ...]]:
        density: list[float] = []
        queue: list[float] = []
        for lane_id, length_m in self._lanes[agent]:
            vehicles = int(self._traci.lane.getLastStepVehicleNumber(lane_id))
            halting = int(self._traci.lane.getLastStepHaltingNumber(lane_id))
            density.append(occupancy(vehicles, length_m))
            queue.append(occupancy(halting, length_m))
        vector = observation_vector(
            self._states[agent],
            tuple(density),
            tuple(queue),
            horizon_s=self._decision_interval_s,
        )
        return vector, tuple(queue)

    def _waiting_sum(self, agent: str) -> float:
        return float(
            sum(self._traci.lane.getWaitingTime(lane_id) for lane_id, _length in self._lanes[agent])
        )

    def _info(self) -> dict[str, Any]:
        return {
            agent: {"time_s": self._time, "waiting": self._waiting[agent]} for agent in self.agents
        }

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


def queue_slice(observation: np.ndarray) -> np.ndarray:
    """The four local queue features inside a local or neighbor observation."""

    return np.asarray(observation[QUEUE_START : QUEUE_START + 4], dtype=np.float32)
