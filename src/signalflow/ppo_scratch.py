"""PPO for discrete actions, in PyTorch, with no Stable-Baselines3.

The math lives in ``generalized_advantage``, ``policy_loss``, and ``value_loss``.
``train_scratch`` is the loop that calls them. A checkpoint is a ``.pt`` file
plus the same JSON sidecar the harness already reads.

The network matches the Milestone 3 Stable-Baselines3 run: a list ``net_arch``
there builds a separate actor and a separate critic, each of those widths,
with tanh and orthogonal initialization. This module does the same. A shared
trunk would be a different model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv
from torch import nn
from torch.distributions import Categorical

from signalflow.domain import NetworkLayout, Scenario, TrainSeed
from signalflow.env import SignalEnv
from signalflow.observe import OBS_DIM
from signalflow.ppo_config import (
    ALGORITHM_SEEDS,
    BATCH_SIZE,
    CLIP_RANGE,
    DECISION_INTERVAL_S,
    DEMAND_POOL,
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
    TOTAL_TIMESTEPS,
    VF_COEF,
)
from signalflow.runner import git_commit

ALGORITHM = "ppo_scratch"


def generalized_advantage(
    rewards: np.ndarray,
    values: np.ndarray,
    bootstrap: np.ndarray,
    continues: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE(λ) advantages and the returns ``advantage + value``.

    ``rewards``, ``values``, ``bootstrap``, and ``continues`` share a shape
    ``(T,)`` or ``(T, N)``. Time is axis 0. Each column is one environment.

    ``bootstrap[t]`` is the value of the state that follows the transition:
    ``V(s_{t+1})`` when the episode continues, ``V(s_T)`` on a time-limit
    truncation, and 0 on a true termination. ``continues[t]`` is 1 when
    ``t + 1`` is the same episode and 0 when the episode ended, including a
    truncation. The carry of the advantage stops at that boundary, but the
    truncation still adds ``gamma * V(s_T)`` through ``bootstrap``.
    """

    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    bootstrap = np.asarray(bootstrap, dtype=np.float64)
    continues = np.asarray(continues, dtype=np.float64)
    if rewards.shape != values.shape or rewards.shape != bootstrap.shape:
        raise ValueError("rewards, values, and bootstrap must share a shape")
    if rewards.shape != continues.shape:
        raise ValueError("continues must match rewards")
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1:], dtype=np.float64)
    for t in range(rewards.shape[0] - 1, -1, -1):
        delta = rewards[t] + gamma * bootstrap[t] - values[t]
        carry = delta + gamma * lam * continues[t] * carry
        advantages[t] = carry
    returns = advantages + values
    return advantages, returns


def policy_loss(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    clip_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped surrogate, as a loss to minimize, and the clip fraction.

    The surrogate PPO maximizes is ``min(r A, clip(r, 1-ε, 1+ε) A)``.
    The loss is the negative of that mean. The clip fraction is the share of
    samples whose probability ratio left ``[1-ε, 1+ε]``.
    """

    if clip_eps <= 0:
        raise ValueError("clip_eps must be positive")
    unclipped = ratio * advantage
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantage
    surrogate = torch.min(unclipped, clipped)
    loss = -surrogate.mean()
    fraction = (ratio - 1.0).abs().gt(clip_eps).float().mean()
    return loss, fraction


def value_loss(
    values: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor | None = None,
    clip: float | None = None,
) -> torch.Tensor:
    """Mean squared error against the GAE return.

    When ``clip`` is set, the value used in the loss cannot move more than
    ``clip`` away from ``old_values``. Stable-Baselines3 leaves this off
    (``clip_range_vf`` is ``None``). The published run does too.
    """

    if clip is None:
        predicted = values
    else:
        if old_values is None:
            raise ValueError("value clipping needs the values from the rollout")
        if clip <= 0:
            raise ValueError("value clip must be positive")
        predicted = old_values + (values - old_values).clamp(-clip, clip)
    return torch.mean((predicted - returns) ** 2)


def explained_variance(values: np.ndarray, returns: np.ndarray) -> float:
    """``1 - Var(return - value) / Var(return)``. Zero when the return is constant."""

    returns = np.asarray(returns, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    variance = float(np.var(returns))
    if variance == 0.0:
        return 0.0
    return float(1.0 - np.var(returns - values) / variance)


def approximate_kl(log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
    """Schulman's approximate reverse KL, ``mean(r - 1 - log r)``, with ``r = π/π_old``."""

    log_ratio = log_prob - old_log_prob
    return torch.mean(torch.exp(log_ratio) - 1.0 - log_ratio)


class ActorCritic(nn.Module):
    """Separate tanh MLPs for the categorical policy and the value.

    ``hidden`` is the width of each network, not a shared trunk. The policy
    head is initialized with gain 0.01 and the value head with gain 1, which
    is the Stable-Baselines3 orthogonal scheme. Hidden layers use gain √2.

    ``critic_dim`` widens the value network's input for training. A row then
    holds the policy's ``obs_dim`` features first and the extra ones after.
    Choosing an action never reads the extra features.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: tuple[int, ...],
        critic_dim: int | None = None,
    ) -> None:
        super().__init__()
        if obs_dim < 1 or n_actions < 2:
            raise ValueError("obs_dim must be positive and n_actions at least 2")
        if len(hidden) == 0 or any(width < 1 for width in hidden):
            raise ValueError("hidden widths must be positive")
        if critic_dim is not None and critic_dim < obs_dim:
            raise ValueError("critic_dim must cover the policy observation")
        self.obs_dim = obs_dim
        self.critic_dim = obs_dim if critic_dim is None else critic_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.actor, actor_dim = _mlp(obs_dim, hidden)
        self.critic, critic_width = _mlp(self.critic_dim, hidden)
        self.policy_head = nn.Linear(actor_dim, n_actions)
        self.value_head = nn.Linear(critic_width, 1)
        _init_linear(self.policy_head, gain=0.01)
        _init_linear(self.value_head, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(obs[..., : self.obs_dim]), self.critic(obs)

    def choose(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        """The action alone, from the policy's own features."""

        logits = self.policy_head(self.actor(obs[..., : self.obs_dim]))
        if deterministic:
            return torch.argmax(logits, dim=-1)
        return Categorical(logits=logits).sample()

    def act(
        self, obs: torch.Tensor, deterministic: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent_pi, latent_v = self.forward(obs)
        dist = Categorical(logits=self.policy_head(latent_pi))
        action = torch.argmax(dist.logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), self.value_head(latent_v).squeeze(-1)

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent_pi, latent_v = self.forward(obs)
        dist = Categorical(logits=self.policy_head(latent_pi))
        log_prob = dist.log_prob(actions)
        return log_prob, dist.entropy(), self.value_head(latent_v).squeeze(-1)


class ScratchPolicy:
    """A saved actor-critic. ``predict`` matches the harness episode runner."""

    def __init__(self, net: ActorCritic) -> None:
        self.net = net
        self.net.eval()

    def predict(self, observation: object, deterministic: bool = True) -> tuple[int, None]:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs.reshape(1, -1)
        if obs.shape != (1, self.net.obs_dim):
            raise ValueError(f"expected one observation of length {self.net.obs_dim}")
        tensor = torch.as_tensor(obs)
        with torch.no_grad():
            action, _log_prob, _value = self.net.act(tensor, deterministic=deterministic)
        return int(action.item()), None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hidden": list(self.net.hidden),
                "n_actions": self.net.n_actions,
                "obs_dim": self.net.obs_dim,
                "state_dict": self.net.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> ScratchPolicy:
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        net = ActorCritic(
            int(payload["obs_dim"]),
            int(payload["n_actions"]),
            tuple(int(width) for width in payload["hidden"]),
        )
        net.load_state_dict(payload["state_dict"])
        return cls(net)


def train_scratch(
    scenario: Scenario,
    out_dir: Path,
    *,
    algorithm_seeds: tuple[TrainSeed, ...] | None = None,
    demand_pool: tuple[TrainSeed, ...] | None = None,
    total_timesteps: int = TOTAL_TIMESTEPS,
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
    reward: str = "delta",
) -> tuple[Path, ...]:
    """Train one checkpoint per algorithm seed. Train seeds only."""

    if scenario.layout is not NetworkLayout.SINGLE:
        raise ValueError("PPO trains on one intersection. The 2x2 is a later milestone.")
    seeds = _default_seeds() if algorithm_seeds is None else algorithm_seeds
    pool = _default_pool() if demand_pool is None else demand_pool
    _require_train_seeds(seeds, "algorithm seed")
    _require_train_seeds(pool, "demand pool")
    return tuple(
        _train_one(
            scenario,
            out_dir,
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
            reward=reward,
        )
        for seed in seeds
    )


def train_cartpole(
    out_dir: Path,
    *,
    total_timesteps: int = 80_000,
    n_envs: int = 8,
    n_steps: int = 128,
    batch_size: int = 256,
    seed: int = 0,
) -> dict[str, float]:
    """Train on CartPole-v1 and return the mean deterministic return over 20 episodes."""

    torch.manual_seed(seed)
    net = ActorCritic(4, 2, NET_ARCH)
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, eps=1e-5)
    envs = SyncVectorEnv(
        [_cartpole_factory(seed + rank) for rank in range(n_envs)],
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    episodes: list[dict[str, float | int]] = []
    try:
        obs, _info = envs.reset(seed=seed)
        steps = 0
        pending_return = np.zeros(n_envs, dtype=np.float64)
        pending_length = np.zeros(n_envs, dtype=np.int64)
        while steps < total_timesteps:
            batch, obs = _collect(
                net,
                envs,
                obs,
                n_steps,
                pending_return,
                pending_length,
                episodes,
                steps,
            )
            steps += n_envs * n_steps
            _update(
                net,
                optimizer,
                batch,
                n_epochs=N_EPOCHS,
                batch_size=batch_size,
                clip_range=CLIP_RANGE,
                ent_coef=ENT_COEF,
                vf_coef=VF_COEF,
                max_grad_norm=MAX_GRAD_NORM,
                gamma=GAMMA,
                gae_lambda=GAE_LAMBDA,
                normalize_advantage=NORMALIZE_ADVANTAGE,
            )
        policy = ScratchPolicy(net)
        out_dir.mkdir(parents=True, exist_ok=True)
        policy.save(out_dir / "cartpole.pt")
        curve = {
            "algorithm": ALGORITHM,
            "algorithm_seed": seed,
            "episodes": episodes,
            "scenario": "CartPole-v1",
        }
        (out_dir / "curve.json").write_text(json.dumps(curve, indent=2) + "\n")
        mean_return = _evaluate_cartpole(policy, episodes=20)
        summary = {
            "deterministic": True,
            "episodes": 20,
            "mean_return": mean_return,
            "timesteps": steps,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        envs.close()


def _train_one(
    scenario: Scenario,
    out_dir: Path,
    *,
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
    reward: str,
) -> Path:
    _check_budget(total_timesteps, n_envs, n_steps, batch_size)
    torch.manual_seed(algorithm_seed.value)
    envs = _signal_vector(
        scenario,
        demand_pool,
        n_envs=n_envs,
        decision_interval_s=decision_interval_s,
        reward=reward,
        seed=algorithm_seed.value,
    )
    net = ActorCritic(OBS_DIM, int(envs.single_action_space.n), net_arch)
    optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, eps=1e-5)
    episodes: list[dict[str, float | int]] = []
    updates: list[dict[str, float | int]] = []
    try:
        obs, _info = envs.reset(seed=algorithm_seed.value)
        steps = 0
        pending_return = np.zeros(n_envs, dtype=np.float64)
        pending_length = np.zeros(n_envs, dtype=np.int64)
        while steps < total_timesteps:
            batch, obs = _collect(
                net,
                envs,
                obs,
                n_steps,
                pending_return,
                pending_length,
                episodes,
                steps,
            )
            steps += n_envs * n_steps
            stats = _update(
                net,
                optimizer,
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
        policy = ScratchPolicy(net)
        policy.save(stem.with_suffix(".pt"))
        sidecar = {
            "algorithm": ALGORITHM,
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
                reward=reward,
            ),
            "observation_dim": OBS_DIM,
            "requested_timesteps": total_timesteps,
            "scenario": scenario.name,
            "schema": 1,
            "total_timesteps": steps,
        }
        stem.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        curve = {
            "algorithm": ALGORITHM,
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
        envs.close()


def _collect(
    net: ActorCritic,
    envs: Any,
    obs: np.ndarray,
    n_steps: int,
    pending_return: np.ndarray,
    pending_length: np.ndarray,
    episodes: list[dict[str, float | int]],
    steps_before: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n_envs = int(envs.num_envs)
    obs_dim = int(np.asarray(obs).shape[-1])
    obs_buf = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
    actions = np.zeros((n_steps, n_envs), dtype=np.int64)
    log_probs = np.zeros((n_steps, n_envs), dtype=np.float64)
    rewards = np.zeros((n_steps, n_envs), dtype=np.float64)
    values = np.zeros((n_steps, n_envs), dtype=np.float64)
    bootstrap = np.zeros((n_steps, n_envs), dtype=np.float64)
    continues = np.ones((n_steps, n_envs), dtype=np.float64)
    net.eval()
    for t in range(n_steps):
        obs_buf[t] = obs
        tensor = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            action, log_prob, value = net.act(tensor, deterministic=False)
        action_np = action.cpu().numpy()
        next_obs, reward, terminated, truncated, info = envs.step(action_np)
        actions[t] = action_np
        log_probs[t] = log_prob.cpu().numpy()
        values[t] = value.cpu().numpy()
        rewards[t] = np.asarray(reward, dtype=np.float64)
        terminated = np.asarray(terminated, dtype=bool)
        truncated = np.asarray(truncated, dtype=bool)
        done = terminated | truncated
        continues[t] = np.where(done, 0.0, 1.0)
        final_obs = _per_env(info, "final_obs", n_envs)
        for index in range(n_envs):
            if terminated[index]:
                bootstrap[t, index] = 0.0
            elif truncated[index]:
                final = final_obs[index]
                if final is None:
                    raise RuntimeError("a truncation did not carry final_obs")
                bootstrap[t, index] = _value_of(net, final)
        pending_return += rewards[t]
        pending_length += 1
        if bool(done.any()):
            _record_finished(
                done,
                info,
                pending_return,
                pending_length,
                episodes,
                steps_before + (t + 1) * n_envs,
            )
        obs = np.asarray(next_obs, dtype=np.float32)
    if np.any(continues[-1] == 1.0):
        with torch.no_grad():
            _actions, _log_prob, next_value = net.act(
                torch.as_tensor(obs, dtype=torch.float32), deterministic=True
            )
        still_going = continues[-1] == 1.0
        bootstrap[-1, still_going] = next_value.cpu().numpy()[still_going]
    for t in range(n_steps - 1):
        still_going = continues[t] == 1.0
        bootstrap[t, still_going] = values[t + 1, still_going]
    net.train()
    return {
        "actions": actions,
        "bootstrap": bootstrap,
        "continues": continues,
        "log_probs": log_probs,
        "observations": obs_buf,
        "rewards": rewards,
        "values": values,
    }, obs


def _update(
    net: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    *,
    n_epochs: int,
    batch_size: int,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    gamma: float,
    gae_lambda: float,
    normalize_advantage: bool,
) -> dict[str, float]:
    advantages, returns = generalized_advantage(
        batch["rewards"],
        batch["values"],
        batch["bootstrap"],
        batch["continues"],
        gamma,
        gae_lambda,
    )
    flat = _flatten(batch, advantages, returns)
    count = flat["observations"].shape[0]
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    clip_fractions: list[float] = []
    kls: list[float] = []
    net.train()
    for _epoch in range(n_epochs):
        order = torch.randperm(count)
        for start in range(0, count, batch_size):
            index = order[start : start + batch_size]
            obs = torch.as_tensor(flat["observations"][index], dtype=torch.float32)
            actions = torch.as_tensor(flat["actions"][index], dtype=torch.int64)
            old_log_prob = torch.as_tensor(flat["log_probs"][index], dtype=torch.float32)
            old_values = torch.as_tensor(flat["values"][index], dtype=torch.float32)
            advantage = torch.as_tensor(flat["advantages"][index], dtype=torch.float32)
            target = torch.as_tensor(flat["returns"][index], dtype=torch.float32)
            log_prob, entropy, values = net.evaluate(obs, actions)
            if "can_switch" in flat:
                # A request that cannot change the light has no effect on the return, so
                # its advantage is noise. The value loss still uses every row.
                acts = torch.as_tensor(flat["can_switch"][index], dtype=torch.bool)
                if int(acts.sum()) < 2:
                    acts = torch.ones_like(acts)
                log_prob, old_log_prob = log_prob[acts], old_log_prob[acts]
                advantage, entropy = advantage[acts], entropy[acts]
            if normalize_advantage and advantage.numel() > 1:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            ratio = torch.exp(log_prob - old_log_prob)
            pg_loss, fraction = policy_loss(ratio, advantage, clip_range)
            # clip is None: the value loss is plain mean squared error, matching
            # Stable-Baselines3's default clip_range_vf. old_values is the
            # rollout prediction the optional clip would be measured from.
            v_loss = value_loss(values, target, old_values=old_values, clip=None)
            loss = pg_loss - ent_coef * entropy.mean() + vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()
            policy_losses.append(float(pg_loss.item()))
            value_losses.append(float(v_loss.item()))
            entropies.append(float(entropy.mean().item()))
            clip_fractions.append(float(fraction.item()))
            kls.append(float(approximate_kl(log_prob.detach(), old_log_prob).item()))
    return {
        "approx_kl": float(np.mean(kls)),
        "clip_fraction": float(np.mean(clip_fractions)),
        "entropy": float(np.mean(entropies)),
        "explained_variance": explained_variance(flat["values"], flat["returns"]),
        "policy_loss": float(np.mean(policy_losses)),
        "value_loss": float(np.mean(value_losses)),
    }


def _flatten(
    batch: dict[str, np.ndarray], advantages: np.ndarray, returns: np.ndarray
) -> dict[str, np.ndarray]:
    time, n_envs = batch["rewards"].shape[:2]
    count = time * n_envs
    optional = {key: batch[key].reshape(count) for key in ("can_switch",) if key in batch}
    return {
        **optional,
        "actions": batch["actions"].reshape(count),
        "advantages": advantages.reshape(count),
        "log_probs": batch["log_probs"].reshape(count),
        "observations": batch["observations"].reshape(count, -1),
        "returns": returns.reshape(count),
        "values": batch["values"].reshape(count),
    }


def _record_finished(
    done: np.ndarray,
    info: dict[str, Any],
    pending_return: np.ndarray,
    pending_length: np.ndarray,
    episodes: list[dict[str, float | int]],
    timesteps: int,
) -> None:
    waiting = _per_env(info.get("final_info", {}), "waiting_mean", len(done))
    for index, finished in enumerate(done):
        if not finished:
            continue
        row: dict[str, float | int] = {
            "length": int(pending_length[index]),
            "reward": float(pending_return[index]),
            "timesteps": timesteps,
        }
        if waiting[index] is not None:
            row["waiting_mean"] = float(waiting[index])
        episodes.append(row)
        pending_return[index] = 0.0
        pending_length[index] = 0


def _per_env(info: dict[str, Any] | None, key: str, n_envs: int) -> list[Any]:
    if not info or key not in info:
        return [None] * n_envs
    values = info[key]
    mask = info.get(f"_{key}")
    out: list[Any] = []
    for index in range(n_envs):
        present = True if mask is None else bool(mask[index])
        if not present:
            out.append(None)
            continue
        item = values[index]
        out.append(None if item is None else item)
    return out


def _value_of(net: ActorCritic, observation: np.ndarray) -> float:
    tensor = torch.as_tensor(np.asarray(observation, dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        _action, _log_prob, value = net.act(tensor, deterministic=True)
    return float(value.item())


def _signal_vector(
    scenario: Scenario,
    demand_pool: tuple[TrainSeed, ...],
    *,
    n_envs: int,
    decision_interval_s: int,
    reward: str,
    seed: int,
) -> Any:
    factories = [
        _signal_factory(scenario, demand_pool, decision_interval_s, reward, seed + rank)
        for rank in range(n_envs)
    ]
    if n_envs == 1:
        return SyncVectorEnv(factories, autoreset_mode=AutoresetMode.SAME_STEP)
    # Workers must not be daemons: each one starts a SUMO process.
    return AsyncVectorEnv(
        factories,
        autoreset_mode=AutoresetMode.SAME_STEP,
        context="spawn",
        daemon=False,
        shared_memory=False,
    )


def _signal_factory(
    scenario: Scenario,
    demand_pool: tuple[TrainSeed, ...],
    decision_interval_s: int,
    reward: str,
    rank_seed: int,
):
    def _make() -> SignalEnv:
        torch.set_num_threads(1)
        env = SignalEnv(
            scenario,
            decision_interval_s=decision_interval_s,
            demand_pool=demand_pool,
            reward=reward,
        )
        env.action_space.seed(rank_seed)
        return env

    return _make


def _cartpole_factory(rank_seed: int):
    def _make():
        import gymnasium as gym

        env = gym.make("CartPole-v1")
        env.reset(seed=rank_seed)
        return env

    return _make


def _evaluate_cartpole(policy: ScratchPolicy, episodes: int) -> float:
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    totals: list[float] = []
    try:
        for index in range(episodes):
            obs, _info = env.reset(seed=10_000 + index)
            done = False
            total = 0.0
            while not done:
                action, _state = policy.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _info = env.step(action)
                total += float(reward)
                done = bool(terminated or truncated)
            totals.append(total)
    finally:
        env.close()
    return float(sum(totals) / len(totals))


def _mlp(in_dim: int, hidden: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    last = in_dim
    for width in hidden:
        linear = nn.Linear(last, width)
        _init_linear(linear, gain=float(np.sqrt(2.0)))
        layers.append(linear)
        layers.append(nn.Tanh())
        last = width
    return nn.Sequential(*layers), last


def _init_linear(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


def _hyperparameters(**values: object) -> dict[str, object]:
    payload = dict(values)
    net_arch = payload["net_arch"]
    if isinstance(net_arch, tuple):
        payload["net_arch"] = list(net_arch)
    payload["device"] = "cpu"
    payload["value_clip"] = None
    payload["learning_rate_schedule"] = "constant"
    payload["adam_eps"] = 1e-5
    return payload


def _check_budget(total_timesteps: int, n_envs: int, n_steps: int, batch_size: int) -> None:
    if type(total_timesteps) is not int or total_timesteps < 1:
        raise ValueError("total_timesteps must be a positive int")
    if type(n_envs) is not int or n_envs < 1:
        raise ValueError("n_envs must be a positive int")
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("n_steps must be a positive int")
    buffer = n_envs * n_steps
    if batch_size <= 1 or buffer % batch_size != 0:
        raise ValueError("batch_size must be greater than 1 and divide n_envs * n_steps")


def _default_seeds() -> tuple[TrainSeed, ...]:
    return tuple(TrainSeed(value) for value in ALGORITHM_SEEDS)


def _default_pool() -> tuple[TrainSeed, ...]:
    return tuple(TrainSeed(value) for value in DEMAND_POOL)


def _require_train_seeds(seeds: tuple[TrainSeed, ...], label: str) -> None:
    if len(seeds) == 0:
        raise ValueError(f"{label} must be non-empty")
    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError(f"{label} must be a TrainSeed")


def _main() -> None:
    from signalflow.curves import plot_scenario

    out = Path("results/cartpole")
    summary = train_cartpole(out)
    figure = Path("results/figures/cartpole-ppo-scratch.png")
    plot_scenario((out / "curve.json",), figure, "CartPole-v1", ylabel="Episode return")
    print(
        f"mean_return={summary['mean_return']:.1f} timesteps={summary['timesteps']} wrote {figure}"
    )


if __name__ == "__main__":
    _main()
