"""From-scratch PPO on an N x N grid, independent or with one shared policy.

The update is ``ppo_scratch._update``. This file only changes whose
transitions go into that update, and whether the observation includes the
neighbor queues.

A step of the grid is one 5 s decision of every light. The rollout stores
those transitions as columns: time, then agent, then environment. GAE runs
down a column. It does not cross from A0 into B0, because those are two
agents at the same moment, not one agent at two moments. The shared update
flattens every column into one list of samples and takes minibatch steps on
that list. The independent update slices the columns by agent and steps that
agent's own network.

Sharing is one ``ActorCritic`` object used at every junction. There is no
agent-id feature. The lanes are already in compass order, and an id would let
the shared net memorize a different rule per corner, which is a second change
on top of tying the weights. A shared checkpoint can remount onto another
grid size for zero-shot evaluation because the observation dim is fixed.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from signalflow.approach_net import ApproachActorCritic
from signalflow.domain import ControllerName, Scenario, TrainSeed
from signalflow.grid_env import GridEnv
from signalflow.observe import OBS_DIM, can_switch, grid_obs_dim
from signalflow.ppo_config import (
    BATCH_SIZE,
    CLIP_RANGE,
    DECISION_INTERVAL_S,
    ENT_COEF,
    GAE_LAMBDA,
    GAMMA,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    N_ENVS,
    N_EPOCHS,
    N_STEPS,
    NET_ARCH,
    NORMALIZE_ADVANTAGE,
    VF_COEF,
)
from signalflow.ppo_scratch import (
    ActorCritic,
    _check_budget,
    _default_pool,
    _hyperparameters,
    _require_train_seeds,
    _update,
)
from signalflow.runner import git_commit
from signalflow.scenarios import junction_ids

# Thirty rollouts of 5 environments x 1024 steps. The single intersection
# requested 150000 steps and finished 151552. This is that budget, rounded up
# to a whole rollout at the width the Mac script runs (two jobs x 5 SUMO
# processes = 10 cores). One 4096-step rollout took 16.4 s shared and 18.2 s
# independent on the Linux machine. DESIGN.md records the measurement.
# All three arms use this number.
GRID_TOTAL_TIMESTEPS = 153_600
# The held-out spread is the sample standard deviation across these seeds.
GRID_ALGORITHM_SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True, slots=True)
class GridOptions:
    """Changes to the published grid trainer. Every default reproduces it.

    ``neighbor_phase`` adds each neighbor's light to the neighbor observation.
    ``skip_forced`` leaves decisions that cannot change the light out of the
    policy loss. ``neighbor_reward`` adds that fraction of each neighbor's reward
    to an agent's own. ``grid_critic`` shows the value network every junction
    while training. The policy still sees only its own observation.
    ``lane_cells`` adds where the cars are on each approach and on the street that
    feeds it, ``neighbor_cells`` the same for the streets around each neighbor, and
    ``lane_speeds`` how slow the cars on the agent's own approaches are.
    ``approach_net`` reads the four approaches with one set of weights.
    """

    neighbor_phase: bool = False
    skip_forced: bool = False
    neighbor_reward: float = 0.0
    grid_critic: bool = False
    lane_cells: bool = False
    neighbor_cells: bool = False
    lane_speeds: bool = False
    approach_net: bool = False


def grid_algorithm_seeds() -> tuple[TrainSeed, ...]:
    return tuple(TrainSeed(value) for value in GRID_ALGORITHM_SEEDS)


# Same clip Stable-Baselines3 uses. A raw time-loss reward is tens of seconds.
# Before the return std has grown, dividing by the initial std of 1 would
# hand the value head a target it then has to unlearn.
_REWARD_CLIP = 10.0


class ReturnScale:
    """Divide a reward by the running std of its discounted return.

    The mean of the return is kept only so the std is around that mean. It is
    not subtracted from the reward. A shared policy uses one std for every
    junction. Independent policies each keep their own, because their updates
    do not share a value head. Evaluation does not call this. Training does,
    and the checkpoint stores the moments so a resumed run divides by the
    same std.
    """

    def __init__(self, n_envs: int, n_agents: int, *, shared: bool, gamma: float) -> None:
        if n_envs < 1 or n_agents < 1:
            raise ValueError("n_envs and n_agents must be positive")
        if not 0.0 <= gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        self.shared = shared
        self.gamma = float(gamma)
        self._returns = np.zeros((n_envs, n_agents), dtype=np.float64)
        width = 1 if shared else n_agents
        self.count = np.full(width, 1e-4, dtype=np.float64)
        self.mean = np.zeros(width, dtype=np.float64)
        self.var = np.ones(width, dtype=np.float64)

    def normalize(self, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        """Scale this step, then drop finished episodes from the return."""

        reward = np.asarray(reward, dtype=np.float64)
        done = np.asarray(done, dtype=bool)
        if reward.shape != self._returns.shape or done.shape != (reward.shape[0],):
            raise ValueError("reward must be (n_envs, n_agents) and done (n_envs,)")
        self._returns = self.gamma * self._returns + reward
        self._update(self._returns)
        scale = np.sqrt(self._std_broadcast() + 1e-8)
        scaled = np.clip(reward / scale, -_REWARD_CLIP, _REWARD_CLIP)
        self._returns[done] = 0.0
        return scaled

    def state(self) -> dict[str, object]:
        return {
            "clip": _REWARD_CLIP,
            "count": [float(value) for value in self.count],
            "gamma": self.gamma,
            "mean": [float(value) for value in self.mean],
            "shared": self.shared,
            "var": [float(value) for value in self.var],
        }

    def _std_broadcast(self) -> np.ndarray:
        if self.shared:
            return self.var
        return self.var.reshape(1, -1)

    def _update(self, returns: np.ndarray) -> None:
        if self.shared:
            flat = returns.reshape(-1)
            self._moments(float(flat.mean()), float(flat.var()), flat.size, 0)
            return
        for index in range(returns.shape[1]):
            column = returns[:, index]
            self._moments(float(column.mean()), float(column.var()), column.size, index)

    def _moments(self, batch_mean: float, batch_var: float, batch_count: int, index: int) -> None:
        delta = batch_mean - self.mean[index]
        total = self.count[index] + batch_count
        new_mean = self.mean[index] + delta * batch_count / total
        m_a = self.var[index] * self.count[index]
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count[index] * batch_count / total
        self.mean[index] = new_mean
        self.var[index] = m2 / total
        self.count[index] = total


_GRID_ALGORITHMS = (
    ControllerName.PPO_INDEPENDENT,
    ControllerName.PPO_SHARED,
    ControllerName.PPO_NEIGHBORS,
)


def agent_columns(array: np.ndarray) -> np.ndarray:
    """Move agents in front of environments.

    ``(T, n_envs, n_agents, ...)`` becomes ``(T, n_agents * n_envs, ...)``.
    Agent 0 occupies the first ``n_envs`` columns, agent 1 the next block.
    """

    if array.ndim < 3:
        raise ValueError("a rollout column array needs time, env, and agent axes")
    time, n_envs, n_agents = array.shape[:3]
    moved = np.moveaxis(array, 2, 1)
    return moved.reshape((time, n_agents * n_envs, *array.shape[3:]))


def agent_block(columns: np.ndarray, agent_index: int, n_agents: int) -> np.ndarray:
    """The columns that belong to one agent."""

    if columns.shape[1] % n_agents != 0:
        raise ValueError("column count is not a multiple of the agent count")
    width = columns.shape[1] // n_agents
    start = agent_index * width
    return columns[:, start : start + width]


def share_rewards(
    rewards: dict[str, float], neighbor_ids: dict[str, tuple[str, ...]], weight: float
) -> dict[str, float]:
    """Each agent's reward plus ``weight`` times the sum of its neighbors' rewards."""

    return {
        agent: own + weight * sum(rewards[other] for other in neighbor_ids[agent])
        for agent, own in rewards.items()
    }


def grid_view(obs: np.ndarray) -> np.ndarray:
    """Append every junction's local features and an agent one-hot to each row.

    ``obs`` is ``(batch, n_agents, obs_dim)``. The one-hot tells a shared value
    network which junction the row belongs to.
    """

    batch, n_agents, _obs_dim = obs.shape
    everyone = np.repeat(obs[:, None, :, :OBS_DIM].reshape(batch, 1, -1), n_agents, axis=1)
    identity = np.repeat(np.eye(n_agents, dtype=obs.dtype)[None], batch, axis=0)
    return np.concatenate([obs, everyone, identity], axis=-1)


def bootstrap_targets(
    terminated: np.ndarray,
    truncated: np.ndarray,
    final_values: np.ndarray,
) -> np.ndarray:
    """Bootstrap value of a finished env: 0 if it terminated, V(s_T) if the clock ran out.

    Continuing envs are left at 0 here. The collector overwrites those from
    V(s_{t+1}) after the rollout, and only where the episode continued.
    """

    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    final_values = np.asarray(final_values, dtype=np.float64)
    if terminated.shape != truncated.shape or final_values.shape[:1] != terminated.shape:
        raise ValueError("terminated, truncated, and final values must share the env axis")
    if np.any(terminated & truncated):
        raise ValueError("a step cannot both terminate and truncate")
    targets = np.zeros_like(final_values)
    targets[terminated] = 0.0
    targets[truncated] = final_values[truncated]
    return targets


class GridPolicy:
    """One network shared by every junction, or one network each."""

    def __init__(
        self,
        nets: dict[str, ActorCritic],
        *,
        shared: bool,
        neighbors: bool,
        neighbor_phase: bool = False,
        lane_cells: bool = False,
        neighbor_cells: bool = False,
        lane_speeds: bool = False,
    ) -> None:
        agents = tuple(nets)
        if not agents:
            raise ValueError("a grid policy needs at least one agent")
        if shared and len({id(net) for net in nets.values()}) != 1:
            raise ValueError("a shared policy is one module, not one copy per junction")
        if not shared and len({id(net) for net in nets.values()}) != len(agents):
            raise ValueError("independent policies are distinct modules")
        self.agents = agents
        self.shared = shared
        self.neighbors = neighbors
        self.neighbor_phase = neighbor_phase
        self.lane_cells = lane_cells
        self.neighbor_cells = neighbor_cells
        self.lane_speeds = lane_speeds
        self.return_scale: dict[str, object] | None = None
        self._nets = nets
        self.obs_dim = next(iter(nets.values())).obs_dim
        self.critic_dim = next(iter(nets.values())).critic_dim
        expected = grid_obs_dim(neighbors, neighbor_phase, lane_cells, neighbor_cells, lane_speeds)
        if self.obs_dim != expected:
            raise ValueError(f"observation dim is {self.obs_dim}, this arm uses {expected}")
        for net in self.modules():
            net.eval()

    def modules(self) -> tuple[ActorCritic, ...]:
        if self.shared:
            return (next(iter(self._nets.values())),)
        return tuple(self._nets[agent] for agent in self.agents)

    def remount(self, agents: tuple[str, ...]) -> GridPolicy:
        """Point a shared policy at another junction set. Independent policies refuse."""

        if not agents:
            raise ValueError("remount needs at least one agent")
        if not self.shared:
            raise ValueError("only a shared policy remounts onto another agent set")
        net = self.modules()[0]
        policy = GridPolicy(
            {agent: net for agent in agents},
            shared=True,
            neighbors=self.neighbors,
            neighbor_phase=self.neighbor_phase,
            lane_cells=self.lane_cells,
            neighbor_cells=self.neighbor_cells,
            lane_speeds=self.lane_speeds,
        )
        policy.return_scale = None if self.return_scale is None else dict(self.return_scale)
        return policy

    def act(
        self, obs: np.ndarray, deterministic: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Actions, log probabilities, and values. ``obs`` is ``(batch, n_agents, critic_dim)``."""

        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 3 or obs.shape[1] != len(self.agents) or obs.shape[2] != self.critic_dim:
            raise ValueError("obs must be (batch, n_agents, critic_dim)")
        batch, n_agents, _obs_dim = obs.shape
        if self.shared:
            net = self.modules()[0]
            flat = torch.as_tensor(obs.reshape(batch * n_agents, self.critic_dim))
            action, log_prob, value = net.act(flat, deterministic)
            return (
                action.detach().cpu().numpy().reshape(batch, n_agents),
                log_prob.detach().cpu().numpy().reshape(batch, n_agents),
                value.detach().cpu().numpy().reshape(batch, n_agents),
            )
        actions = np.zeros((batch, n_agents), dtype=np.int64)
        log_probs = np.zeros((batch, n_agents), dtype=np.float64)
        values = np.zeros((batch, n_agents), dtype=np.float64)
        for index, agent in enumerate(self.agents):
            action, log_prob, value = self._nets[agent].act(
                torch.as_tensor(obs[:, index]), deterministic
            )
            actions[:, index] = action.detach().cpu().numpy()
            log_probs[:, index] = log_prob.detach().cpu().numpy()
            values[:, index] = value.detach().cpu().numpy()
        return actions, log_probs, values

    def action(self, agent: str, observation: np.ndarray, deterministic: bool = True) -> int:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim != 1 or obs.shape != (self.obs_dim,):
            raise ValueError(f"expected one observation of length {self.obs_dim}")
        if self.shared:
            net = self.modules()[0]
        else:
            if agent not in self._nets:
                raise KeyError(f"independent policy has no weights for {agent}")
            net = self._nets[agent]
        with torch.no_grad():
            chosen = net.choose(torch.as_tensor(obs).reshape(1, -1), deterministic)
        return int(chosen.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        net = self.modules()[0]
        payload: dict[str, Any] = {
            "agents": list(self.agents),
            "approach_net": isinstance(net, ApproachActorCritic),
            "critic_dim": self.critic_dim,
            "hidden": list(net.hidden),
            "kind": "ppo_grid",
            "lane_cells": self.lane_cells,
            "lane_speeds": self.lane_speeds,
            "n_actions": net.n_actions,
            "neighbor_cells": self.neighbor_cells,
            "neighbor_phase": self.neighbor_phase,
            "neighbors": self.neighbors,
            "obs_dim": self.obs_dim,
            "shared": self.shared,
        }
        if self.shared:
            payload["state_dict"] = _cpu_state(net)
        else:
            payload["state_dicts"] = {agent: _cpu_state(self._nets[agent]) for agent in self.agents}
        if self.return_scale is not None:
            payload["return_scale"] = self.return_scale
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path) -> GridPolicy:
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("kind") != "ppo_grid":
            raise ValueError(f"{path} is not a grid PPO checkpoint")
        hidden = tuple(int(width) for width in payload["hidden"])
        obs_dim = int(payload["obs_dim"])
        n_actions = int(payload["n_actions"])
        critic_dim = int(payload.get("critic_dim", obs_dim))
        shared = bool(payload["shared"])
        neighbors = bool(payload["neighbors"])
        agents = tuple(payload["agents"])
        if shared:
            if payload.get("approach_net", False):
                net = ApproachActorCritic(
                    hidden,
                    neighbor_cells=bool(payload.get("neighbor_cells", False)),
                    lane_speeds=bool(payload.get("lane_speeds", False)),
                )
            else:
                net = ActorCritic(obs_dim, n_actions, hidden, critic_dim)
            net.load_state_dict(payload["state_dict"])
            nets = {agent: net for agent in agents}
        else:
            nets = {}
            for agent in agents:
                net = ActorCritic(obs_dim, n_actions, hidden, critic_dim)
                net.load_state_dict(payload["state_dicts"][agent])
                nets[agent] = net
        policy = cls(
            nets,
            shared=shared,
            neighbors=neighbors,
            neighbor_phase=bool(payload.get("neighbor_phase", False)),
            lane_cells=bool(payload.get("lane_cells", False)),
            neighbor_cells=bool(payload.get("neighbor_cells", False)),
            lane_speeds=bool(payload.get("lane_speeds", False)),
        )
        saved = payload.get("return_scale")
        policy.return_scale = None if saved is None else dict(saved)
        return policy


def train_grid(
    scenario: Scenario,
    out_dir: Path,
    algorithm: ControllerName,
    *,
    algorithm_seeds: tuple[TrainSeed, ...] | None = None,
    demand_pool: tuple[TrainSeed, ...] | None = None,
    total_timesteps: int = GRID_TOTAL_TIMESTEPS,
    n_envs: int = N_ENVS,
    n_steps: int = N_STEPS,
    batch_size: int = BATCH_SIZE,
    n_epochs: int = N_EPOCHS,
    learning_rate: float = LEARNING_RATE,
    gamma: float = GAMMA,
    gae_lambda: float = GAE_LAMBDA,
    clip_range: float = CLIP_RANGE,
    ent_coef: float = ENT_COEF,
    vf_coef: float = VF_COEF,
    max_grad_norm: float = MAX_GRAD_NORM,
    net_arch: tuple[int, ...] = NET_ARCH,
    normalize_advantage: bool = NORMALIZE_ADVANTAGE,
    decision_interval_s: int = DECISION_INTERVAL_S,
    options: GridOptions = GridOptions(),
) -> tuple[Path, ...]:
    """Train one checkpoint per algorithm seed.

    The env reward is local time loss in seconds. Before the update, that
    reward is divided by the running std of the discounted return.
    """

    if not scenario.layout.is_grid:
        raise ValueError("grid PPO trains on a grid layout")
    if algorithm not in _GRID_ALGORITHMS:
        raise ValueError(f"{algorithm.value} is not a grid PPO arm")
    seeds = grid_algorithm_seeds() if algorithm_seeds is None else algorithm_seeds
    pool = _default_pool() if demand_pool is None else demand_pool
    _require_train_seeds(seeds, "algorithm seed")
    _require_train_seeds(pool, "demand pool")
    _check_budget(total_timesteps, n_envs, n_steps, batch_size)
    shared, neighbors = _arm(algorithm)
    agents = junction_ids(scenario.layout)
    return tuple(
        _train_one(
            scenario,
            out_dir,
            algorithm=algorithm,
            shared=shared,
            neighbors=neighbors,
            agents=agents,
            algorithm_seed=seed,
            demand_pool=pool,
            total_timesteps=total_timesteps,
            n_envs=n_envs,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            gamma=gamma,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            net_arch=net_arch,
            normalize_advantage=normalize_advantage,
            decision_interval_s=decision_interval_s,
            options=options,
        )
        for seed in seeds
    )


def run_grid_episode(
    policy: GridPolicy,
    scenario: Scenario,
    seed: TrainSeed | Any,
    work_dir: Path,
    *,
    decision_interval_s: int = DECISION_INTERVAL_S,
) -> tuple:
    """One hour. Actions are the mode of each categorical."""

    env = GridEnv(
        scenario,
        decision_interval_s=decision_interval_s,
        neighbors=policy.neighbors,
        neighbor_phase=policy.neighbor_phase,
        lane_cells=policy.lane_cells,
        neighbor_cells=policy.neighbor_cells,
        lane_speeds=policy.lane_speeds,
        work_dir=work_dir,
    )
    try:
        observations, _info = env.reset(options={"demand_seed": seed})
        while True:
            actions = {
                agent: policy.action(agent, observations[agent], deterministic=True)
                for agent in env.agents
            }
            observations, _rewards, _terms, truncations, info = env.step(actions)
            if truncations[env.agents[0]]:
                return info[env.agents[0]]["trips"]
    finally:
        env.close()


def _arm(algorithm: ControllerName) -> tuple[bool, bool]:
    if algorithm is ControllerName.PPO_INDEPENDENT:
        return False, False
    if algorithm is ControllerName.PPO_SHARED:
        return True, False
    if algorithm is ControllerName.PPO_NEIGHBORS:
        return True, True
    raise AssertionError(algorithm)


def _make_policy(
    agents: tuple[str, ...],
    shared: bool,
    neighbors: bool,
    hidden: tuple[int, ...],
    seed: int,
    neighbor_phase: bool = False,
    grid_critic: bool = False,
    lane_cells: bool = False,
    neighbor_cells: bool = False,
    lane_speeds: bool = False,
    approach_net: bool = False,
) -> GridPolicy:
    if approach_net and (not shared or not lane_cells or grid_critic):
        raise ValueError("the approach network is shared, reads lane cells, and has no grid critic")
    torch.manual_seed(seed)
    obs_dim = grid_obs_dim(neighbors, neighbor_phase, lane_cells, neighbor_cells, lane_speeds)
    critic_dim = obs_dim + len(agents) * (OBS_DIM + 1) if grid_critic else None
    if approach_net:
        net = ApproachActorCritic(hidden, neighbor_cells=neighbor_cells, lane_speeds=lane_speeds)
        nets = dict.fromkeys(agents, net)
    elif shared:
        net = ActorCritic(obs_dim, 2, hidden, critic_dim)
        nets = {agent: net for agent in agents}
    else:
        nets = {agent: ActorCritic(obs_dim, 2, hidden, critic_dim) for agent in agents}
    return GridPolicy(
        nets,
        shared=shared,
        neighbors=neighbors,
        neighbor_phase=neighbor_phase,
        lane_cells=lane_cells,
        neighbor_cells=neighbor_cells,
        lane_speeds=lane_speeds,
    )


def _train_one(
    scenario: Scenario,
    out_dir: Path,
    *,
    algorithm: ControllerName,
    shared: bool,
    neighbors: bool,
    agents: tuple[str, ...],
    algorithm_seed: TrainSeed,
    demand_pool: tuple[TrainSeed, ...],
    total_timesteps: int,
    n_envs: int,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    learning_rate: float,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    net_arch: tuple[int, ...],
    normalize_advantage: bool,
    decision_interval_s: int,
    options: GridOptions,
) -> Path:
    policy = _make_policy(
        agents,
        shared,
        neighbors,
        net_arch,
        algorithm_seed.value,
        options.neighbor_phase,
        options.grid_critic,
        options.lane_cells,
        options.neighbor_cells,
        options.lane_speeds,
        options.approach_net,
    )
    optimizers: dict[str, torch.optim.Optimizer] = {}
    if shared:
        optimizer = torch.optim.Adam(policy.modules()[0].parameters(), lr=learning_rate, eps=1e-5)
        optimizers = {agent: optimizer for agent in policy.agents}
    else:
        optimizers = {
            agent: torch.optim.Adam(policy._nets[agent].parameters(), lr=learning_rate, eps=1e-5)
            for agent in policy.agents
        }
    pool = _Pool(
        scenario,
        demand_pool,
        decision_interval_s,
        neighbors,
        n_envs,
        algorithm_seed.value,
        agents,
        options.neighbor_phase,
        options.neighbor_reward,
        options.grid_critic,
        options.lane_cells,
        options.neighbor_cells,
        options.lane_speeds,
    )
    scale = ReturnScale(n_envs, len(policy.agents), shared=shared, gamma=gamma)
    episodes: list[dict[str, float | int]] = []
    updates: list[dict[str, float | int]] = []
    try:
        obs = pool.reset(seeded=True)
        steps = 0
        pending_return = np.zeros(n_envs, dtype=np.float64)
        pending_length = np.zeros(n_envs, dtype=np.int64)
        while steps < total_timesteps:
            batch, obs = _collect(
                policy,
                pool,
                obs,
                n_steps,
                pending_return,
                pending_length,
                episodes,
                steps,
                scale,
            )
            if options.skip_forced:
                batch["can_switch"] = can_switch(batch["observations"])
            steps += n_envs * n_steps
            stats = _learn(
                policy,
                optimizers,
                batch,
                n_epochs=n_epochs,
                batch_size=batch_size,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                gamma=gamma,
                gae_lambda=gae_lambda,
                normalize_advantage=normalize_advantage,
            )
            stats["timesteps"] = steps
            updates.append(stats)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_dir / f"seed-{algorithm_seed.value}"
        policy.return_scale = scale.state()
        policy.save(stem.with_suffix(".pt"))
        sidecar = {
            "algorithm": algorithm.value,
            "algorithm_seed": algorithm_seed.value,
            "decision_interval_s": decision_interval_s,
            "demand_pool": [seed.value for seed in demand_pool],
            "git_commit": git_commit(),
            "hyperparameters": _hyperparameters(
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                net_arch=net_arch,
                normalize_advantage=normalize_advantage,
                n_envs=n_envs,
                reward="time_loss",
                reward_norm="return_std",
            ),
            "return_scale": scale.state(),
            "neighbors": neighbors,
            "observation_dim": policy.obs_dim,
            "requested_timesteps": total_timesteps,
            "scenario": scenario.name,
            "schema": 1,
            "shared": shared,
            "total_timesteps": steps,
        }
        sidecar["hyperparameters"]["neighbors"] = neighbors
        sidecar["hyperparameters"]["shared"] = shared
        sidecar["options"] = asdict(options)
        stem.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        curve = {
            "algorithm": algorithm.value,
            "algorithm_seed": algorithm_seed.value,
            "episodes": episodes,
            "scenario": scenario.name,
            "schema": 1,
            "updates": updates,
        }
        (out_dir / f"seed-{algorithm_seed.value}.curve.json").write_text(
            json.dumps(curve, indent=2) + "\n"
        )
        return stem.with_suffix(".pt")
    finally:
        pool.close()


def _learn(
    policy: GridPolicy,
    optimizers: dict[str, torch.optim.Optimizer],
    batch: dict[str, np.ndarray],
    **kwargs: Any,
) -> dict[str, float]:
    columns = {key: agent_columns(value) for key, value in batch.items()}
    n_agents = len(policy.agents)
    if policy.shared:
        # One optimizer, one parameter vector. Calling the update once is the
        # batch: every agent's columns are already in ``columns``.
        return _update(policy.modules()[0], optimizers[policy.agents[0]], columns, **kwargs)
    rows = []
    for index, agent in enumerate(policy.agents):
        sliced = {key: agent_block(value, index, n_agents) for key, value in columns.items()}
        rows.append(_update(policy._nets[agent], optimizers[agent], sliced, **kwargs))
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _collect(
    policy: GridPolicy,
    pool: _Pool,
    obs: np.ndarray,
    n_steps: int,
    pending_return: np.ndarray,
    pending_length: np.ndarray,
    episodes: list[dict[str, float | int]],
    steps_before: int,
    scale: ReturnScale,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n_envs, n_agents, obs_dim = obs.shape
    obs_buf = np.zeros((n_steps, n_envs, n_agents, obs_dim), dtype=np.float32)
    actions = np.zeros((n_steps, n_envs, n_agents), dtype=np.int64)
    log_probs = np.zeros((n_steps, n_envs, n_agents), dtype=np.float64)
    rewards = np.zeros((n_steps, n_envs, n_agents), dtype=np.float64)
    values = np.zeros((n_steps, n_envs, n_agents), dtype=np.float64)
    bootstrap = np.zeros((n_steps, n_envs, n_agents), dtype=np.float64)
    continues = np.ones((n_steps, n_envs, n_agents), dtype=np.float64)
    for net in policy.modules():
        net.eval()
    for t in range(n_steps):
        obs_buf[t] = obs
        action, log_prob, value = policy.act(obs, deterministic=False)
        actions[t] = action
        log_probs[t] = log_prob
        values[t] = value
        nxt, reward, terminated, truncated, finals, waiting_mean = pool.step(action)
        done = terminated | truncated
        reward = scale.normalize(reward, done)
        rewards[t] = reward
        continues[t] = np.where(done[:, None], 0.0, 1.0)
        if np.any(done):
            final_values = np.zeros((n_envs, n_agents), dtype=np.float64)
            if np.any(truncated):
                _actions, _log_prob, valued = policy.act(finals[truncated], deterministic=True)
                final_values[truncated] = valued
            bootstrap[t] = bootstrap_targets(terminated, truncated, final_values)
            pending_return += reward.sum(axis=1)
            pending_length += 1
            _record(
                done,
                waiting_mean,
                pending_return,
                pending_length,
                episodes,
                steps_before + (t + 1) * n_envs,
            )
        else:
            pending_return += reward.sum(axis=1)
            pending_length += 1
        obs = nxt
    if np.any(continues[-1] == 1.0):
        _actions, _log_prob, nxt_value = policy.act(obs, deterministic=True)
        still = continues[-1] == 1.0
        bootstrap[-1][still] = nxt_value[still]
    for t in range(n_steps - 1):
        still = continues[t] == 1.0
        bootstrap[t][still] = values[t + 1][still]
    batch = {
        "actions": actions,
        "bootstrap": bootstrap,
        "continues": continues,
        "log_probs": log_probs,
        "observations": obs_buf,
        "rewards": rewards,
        "values": values,
    }
    return batch, obs


def _record(
    done: np.ndarray,
    waiting_mean: list[float | None],
    pending_return: np.ndarray,
    pending_length: np.ndarray,
    episodes: list[dict[str, float | int]],
    timesteps: int,
) -> None:
    for index, finished in enumerate(done):
        if not finished:
            continue
        row: dict[str, float | int] = {
            "length": int(pending_length[index]),
            "reward": float(pending_return[index]),
            "timesteps": timesteps,
        }
        if waiting_mean[index] is not None:
            row["waiting_mean"] = float(waiting_mean[index])
        episodes.append(row)
        pending_return[index] = 0.0
        pending_length[index] = 0


class _Pool:
    """One SUMO process per env. Workers are not daemons, because each starts SUMO."""

    def __init__(
        self,
        scenario: Scenario,
        demand_pool: tuple[TrainSeed, ...],
        decision_interval_s: int,
        neighbors: bool,
        n_envs: int,
        seed: int,
        agents: tuple[str, ...],
        neighbor_phase: bool = False,
        neighbor_reward: float = 0.0,
        grid_critic: bool = False,
        lane_cells: bool = False,
        neighbor_cells: bool = False,
        lane_speeds: bool = False,
    ) -> None:
        self.agents = agents
        self._seed = seed
        self._view = grid_view if grid_critic else np.asarray
        context = get_context("spawn")
        self._procs = []
        self._conns = []
        for _rank in range(n_envs):
            parent, child = context.Pipe(duplex=True)
            proc = context.Process(
                target=_grid_worker,
                args=(
                    child,
                    scenario,
                    demand_pool,
                    decision_interval_s,
                    neighbors,
                    neighbor_phase,
                    neighbor_reward,
                    lane_cells,
                    neighbor_cells,
                    lane_speeds,
                ),
                daemon=False,
            )
            proc.start()
            child.close()
            self._procs.append(proc)
            self._conns.append(parent)

    def reset(self, *, seeded: bool) -> np.ndarray:
        for rank, conn in enumerate(self._conns):
            # The first reset seeds Gymnasium's generator. Later resets, after
            # a time limit, keep that generator so the demand pool keeps drawing.
            conn.send(("reset", self._seed + rank if seeded else None))
        packed = [self._recv(conn) for conn in self._conns]
        return self._view(np.stack([item["obs"] for item in packed]).astype(np.float32))

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float | None]]:
        for index, conn in enumerate(self._conns):
            payload = {agent: int(actions[index, slot]) for slot, agent in enumerate(self.agents)}
            conn.send(("step", payload))
        packed = [self._recv(conn) for conn in self._conns]
        obs = np.stack([item["obs"] for item in packed]).astype(np.float32)
        reward = np.stack([item["reward"] for item in packed]).astype(np.float64)
        terminated = np.array([item["terminated"] for item in packed], dtype=bool)
        truncated = np.array([item["truncated"] for item in packed], dtype=bool)
        finals = np.zeros_like(obs)
        for index, item in enumerate(packed):
            if item["final"] is not None:
                finals[index] = item["final"]
        waiting = [item["waiting_mean"] for item in packed]
        return self._view(obs), reward, terminated, truncated, self._view(finals), waiting

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        self._conns.clear()
        self._procs.clear()

    @staticmethod
    def _recv(conn: Any) -> dict[str, Any]:
        status, payload = conn.recv()
        if status == "error":
            raise RuntimeError(payload)
        return payload


def _cpu_state(net: ActorCritic) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in net.state_dict().items()}


def _grid_worker(
    conn: Any,
    scenario: Scenario,
    demand_pool: tuple[TrainSeed, ...],
    decision_interval_s: int,
    neighbors: bool,
    neighbor_phase: bool,
    neighbor_reward: float,
    lane_cells: bool,
    neighbor_cells: bool,
    lane_speeds: bool,
) -> None:
    torch.set_num_threads(1)
    env = GridEnv(
        scenario,
        decision_interval_s=decision_interval_s,
        neighbors=neighbors,
        neighbor_phase=neighbor_phase,
        lane_cells=lane_cells,
        neighbor_cells=neighbor_cells,
        lane_speeds=lane_speeds,
        demand_pool=demand_pool,
    )
    try:
        while True:
            message = conn.recv()
            if message is None:
                break
            command, payload = message
            try:
                if command == "reset":
                    observations, _info = env.reset(seed=payload)
                    conn.send(("ok", {"obs": _stack(env, observations)}))
                elif command == "step":
                    observations, rewards, terminations, truncations, info = env.step(payload)
                    if neighbor_reward:
                        rewards = share_rewards(rewards, env.neighbor_ids, neighbor_reward)
                    truncated = bool(truncations[env.agents[0]])
                    terminated = bool(terminations[env.agents[0]])
                    final = _stack(env, observations) if truncated or terminated else None
                    waiting_mean = None
                    if truncated:
                        waiting_mean = float(
                            np.mean([info[agent]["waiting_mean"] for agent in env.agents])
                        )
                    if truncated or terminated:
                        observations, _info = env.reset(seed=None)
                    conn.send(
                        (
                            "ok",
                            {
                                "final": final,
                                "obs": _stack(env, observations),
                                "reward": np.asarray(
                                    [rewards[agent] for agent in env.agents], dtype=np.float64
                                ),
                                "terminated": terminated,
                                "truncated": truncated,
                                "waiting_mean": waiting_mean,
                            },
                        )
                    )
                else:
                    raise RuntimeError(f"unknown worker command {command}")
            except Exception:
                conn.send(("error", traceback.format_exc()))
                break
    finally:
        env.close()
        try:
            conn.close()
        except OSError:
            pass


def _stack(env: GridEnv, observations: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([observations[agent] for agent in env.agents]).astype(np.float32)
