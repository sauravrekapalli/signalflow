"""Run a saved PPO policy inside ``SignalEnv`` and read tripinfo.

The policy's action is a request. Yellow and min green still come from
``signals.advance``. This module accepts a train seed or an eval seed because
both the training diagnosis and the held-out harness call it. The harness is
what refuses a train seed. Do not score held-out seeds from the training script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from signalflow.domain import EvalSeed, Scenario, TrainSeed
from signalflow.env import SignalEnv
from signalflow.metrics import parse_tripinfo
from signalflow.runner import SumoFailed


def load_policy(path: Path) -> Any:
    from stable_baselines3 import PPO

    if not path.is_file():
        raise FileNotFoundError(path)
    return PPO.load(path, device="cpu")


def run_policy_episode(
    model: Any,
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
    work_dir: Path,
    *,
    decision_interval_s: int,
    deterministic: bool = True,
) -> tuple:
    """One episode. Returns the trips ``metrics.parse_tripinfo`` would return."""

    if type(seed) is not TrainSeed and type(seed) is not EvalSeed:
        raise TypeError("a policy episode takes a TrainSeed or an EvalSeed")
    env = SignalEnv(
        scenario,
        decision_interval_s=decision_interval_s,
        control=True,
        work_dir=work_dir,
    )
    try:
        observation, _info = env.reset(options={"demand_seed": seed})
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        while not terminated and not truncated:
            action, _state = model.predict(observation, deterministic=deterministic)
            observation, _reward, terminated, truncated, info = env.step(_scalar_action(action))
        trips = info.get("trips")
        if trips is None:
            if not env.tripinfo_path.is_file():
                raise SumoFailed("SUMO did not write tripinfo")
            trips = parse_tripinfo(env.tripinfo_path)
        return trips
    finally:
        env.close()


def _scalar_action(action: object) -> int:
    if isinstance(action, np.ndarray):
        flat = action.reshape(-1)
        if flat.size != 1:
            raise ValueError("policy returned more than one action")
        action = flat[0]
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
        raise TypeError("policy action must be an integer")
    return int(action)
