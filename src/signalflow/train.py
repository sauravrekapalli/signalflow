"""Train Stable-Baselines3 PPO on the single-intersection environment.

Demand seeds are drawn from a train-only pool. Algorithm seeds are train seeds
too. This module has no path that accepts an ``EvalSeed``. Held-out scoring is
``signalflow-eval``, after the checkpoint exists.

Device is CPU so a Mac and this Linux runner take the same code path.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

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

CURVE_SCHEMA = 1


def default_demand_pool() -> tuple[TrainSeed, ...]:
    return tuple(TrainSeed(value) for value in DEMAND_POOL)


def default_algorithm_seeds() -> tuple[TrainSeed, ...]:
    return tuple(TrainSeed(value) for value in ALGORITHM_SEEDS)


def train_scenario(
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
    if scenario.layout is not NetworkLayout.SINGLE:
        raise ValueError("PPO trains on one intersection. The 2x2 is a later milestone.")
    seeds = default_algorithm_seeds() if algorithm_seeds is None else algorithm_seeds
    pool = default_demand_pool() if demand_pool is None else demand_pool
    _require_train_seeds(seeds, "algorithm seed")
    _require_train_seeds(pool, "demand pool")
    checkpoints = [
        train_one(
            scenario,
            out_dir,
            algorithm_seed=algorithm_seed,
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
        for algorithm_seed in seeds
    ]
    return tuple(checkpoints)


def train_one(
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
    reward: str = "delta",
) -> Path:
    """Train one algorithm seed. Returns the ``.zip`` checkpoint path."""

    import torch
    from stable_baselines3 import PPO

    if type(algorithm_seed) is not TrainSeed:
        raise TypeError("algorithm seed must be a TrainSeed")
    _require_train_seeds(demand_pool, "demand pool")
    if scenario.layout is not NetworkLayout.SINGLE:
        raise ValueError("PPO trains on one intersection. The 2x2 is a later milestone.")
    if type(total_timesteps) is not int or total_timesteps < 1:
        raise ValueError("total_timesteps must be a positive int")
    if type(n_envs) is not int or n_envs < 1:
        raise ValueError("n_envs must be a positive int")
    buffer = n_envs * n_steps
    if batch_size <= 1 or buffer % batch_size != 0:
        raise ValueError(
            f"batch_size {batch_size} must be > 1 and divide n_envs * n_steps ({buffer})"
        )
    torch.set_num_threads(1)
    started = time.perf_counter()
    print(
        f"train {scenario.name} algorithm_seed={algorithm_seed.value} "
        f"timesteps={total_timesteps} n_envs={n_envs}",
        flush=True,
    )
    callback_cls = _callback_class()
    vec = _vector_env(
        scenario,
        demand_pool,
        n_envs=n_envs,
        decision_interval_s=decision_interval_s,
        reward=reward,
    )
    try:
        callback = callback_cls()
        model = PPO(
            "MlpPolicy",
            vec,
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
            normalize_advantage=normalize_advantage,
            policy_kwargs={"net_arch": list(net_arch)},
            seed=algorithm_seed.value,
            device="cpu",
            verbose=0,
        )
        model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = out_dir / f"seed-{algorithm_seed.value}"
        model.save(stem)
        zip_path = Path(f"{stem}.zip")
        if not zip_path.is_file():
            raise RuntimeError(f"PPO did not write {zip_path}")
        hyper = _hyperparameters(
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
        )
        sidecar = {
            "algorithm_seed": algorithm_seed.value,
            "decision_interval_s": decision_interval_s,
            "demand_pool": [seed.value for seed in demand_pool],
            "git_commit": git_commit(),
            "hyperparameters": hyper,
            "observation_dim": OBS_DIM,
            "requested_timesteps": total_timesteps,
            "scenario": scenario.name,
            "schema": CURVE_SCHEMA,
            "total_timesteps": int(model.num_timesteps),
        }
        stem.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
        curve = {
            "algorithm_seed": algorithm_seed.value,
            "episodes": callback.episodes,
            "scenario": scenario.name,
            "schema": CURVE_SCHEMA,
            "updates": callback.updates,
        }
        curve_path = out_dir / f"seed-{algorithm_seed.value}.curve.json"
        curve_path.write_text(json.dumps(curve, indent=2, sort_keys=True) + "\n")
    finally:
        vec.close()
    elapsed = time.perf_counter() - started
    print(
        f"wrote {zip_path} in {elapsed:.1f}s ({total_timesteps / elapsed:.1f} steps/s)",
        flush=True,
    )
    return zip_path


def _callback_class():
    from stable_baselines3.common.callbacks import BaseCallback

    class CurveCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.episodes: list[dict[str, float | int]] = []
            self.updates: list[dict[str, float | int]] = []

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                episode = info.get("episode")
                if not episode:
                    continue
                row: dict[str, float | int] = {
                    "length": int(episode["l"]),
                    "reward": float(episode["r"]),
                    "timesteps": int(self.num_timesteps),
                }
                if "waiting_mean" in episode:
                    row["waiting_mean"] = float(episode["waiting_mean"])
                self.episodes.append(row)
            return True

        def _on_rollout_start(self) -> None:
            # The previous update is still in the logger. dump() clears it
            # after this hook, once the next rollout has started.
            self._snapshot()

        def _on_training_end(self) -> None:
            self._snapshot()

        def _snapshot(self) -> None:
            named = self.model.logger.name_to_value
            if "train/entropy_loss" not in named:
                return
            self.updates.append(
                {
                    "entropy_loss": float(named["train/entropy_loss"]),
                    "explained_variance": float(named.get("train/explained_variance", 0.0)),
                    "policy_gradient_loss": float(named["train/policy_gradient_loss"]),
                    "timesteps": int(self.num_timesteps),
                    "value_loss": float(named["train/value_loss"]),
                }
            )

    return CurveCallback


def _vector_env(
    scenario: Scenario,
    demand_pool: tuple[TrainSeed, ...],
    *,
    n_envs: int,
    decision_interval_s: int,
    reward: str,
):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def factory(_rank: int):
        def _init():
            import torch

            torch.set_num_threads(1)
            env = SignalEnv(
                scenario,
                decision_interval_s=decision_interval_s,
                demand_pool=demand_pool,
                reward=reward,
            )
            # waiting_mean is the level of W, not the telescoping return.
            # Episode return sums to about zero whenever the hour ends empty.
            return Monitor(env, info_keywords=("waiting_mean",))

        return _init

    builders = [factory(rank) for rank in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(builders)
    return SubprocVecEnv(builders, start_method="spawn")


def _hyperparameters(
    *,
    learning_rate: float,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    gamma: float,
    gae_lambda: float,
    clip_range: float,
    ent_coef: float,
    vf_coef: float,
    max_grad_norm: float,
    net_arch: tuple[int, ...],
    normalize_advantage: bool,
    n_envs: int,
    reward: str,
) -> dict[str, object]:
    return {
        "batch_size": batch_size,
        "clip_range": clip_range,
        "device": "cpu",
        "ent_coef": ent_coef,
        "gae_lambda": gae_lambda,
        "gamma": gamma,
        "learning_rate": learning_rate,
        "max_grad_norm": max_grad_norm,
        "n_envs": n_envs,
        "n_epochs": n_epochs,
        "n_steps": n_steps,
        "net_arch": list(net_arch),
        "normalize_advantage": normalize_advantage,
        "reward": reward,
        "vf_coef": vf_coef,
    }


def _require_train_seeds(seeds: tuple[TrainSeed, ...], label: str) -> None:
    if len(seeds) == 0:
        raise ValueError(f"{label} must be non-empty")
    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError(f"{label} must be a TrainSeed")
