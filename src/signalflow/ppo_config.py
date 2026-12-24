"""Frozen PPO settings.

Chosen on train seeds only. Held-out seeds are not read here. ``signalflow-train``
uses these values. A smoke test may pass a shorter budget; it does not edit
this file.

``TOTAL_TIMESTEPS`` is the budget of the published run. Change it only when a
new train-seed comparison says so, and record that comparison in DESIGN.md.
"""

from __future__ import annotations

DECISION_INTERVAL_S = 5
# Twenty departure patterns, all inside the train range. Evaluation never draws these.
DEMAND_POOL = tuple(range(20))
ALGORITHM_SEEDS = (0, 1, 2)
# 50k steps were still reducing rush-hour waiting. By 150k the curve had flattened.
# A waiting-level reward was worse on the train-seed 95th percentile, so the
# published run keeps the delta reward and this budget.
TOTAL_TIMESTEPS = 150_000
N_ENVS = 4
N_STEPS = 1024
BATCH_SIZE = 256
N_EPOCHS = 10
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
# SB3's default entropy coefficient is 0. A two-action policy can collapse to
# one phase. 0.01 keeps a little randomness in the rollout without swamping
# the waiting-time reward.
ENT_COEF = 0.01
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
NET_ARCH = (64, 64)
NORMALIZE_ADVANTAGE = True


def discount_for_interval(decision_interval_s: int) -> tuple[float, float]:
    """``gamma`` and ``gae_lambda`` that look as many seconds ahead as the 5 s settings."""

    power = decision_interval_s / DECISION_INTERVAL_S
    return GAMMA**power, GAE_LAMBDA**power


def hyperparameters() -> dict[str, object]:
    """JSON-ready copy of the frozen training settings."""

    return {
        "algorithm_seeds": list(ALGORITHM_SEEDS),
        "batch_size": BATCH_SIZE,
        "clip_range": CLIP_RANGE,
        "decision_interval_s": DECISION_INTERVAL_S,
        "demand_pool": list(DEMAND_POOL),
        "device": "cpu",
        "ent_coef": ENT_COEF,
        "gae_lambda": GAE_LAMBDA,
        "gamma": GAMMA,
        "learning_rate": LEARNING_RATE,
        "max_grad_norm": MAX_GRAD_NORM,
        "n_epochs": N_EPOCHS,
        "n_envs": N_ENVS,
        "n_steps": N_STEPS,
        "net_arch": list(NET_ARCH),
        "normalize_advantage": NORMALIZE_ADVANTAGE,
        "reward": "delta",
        "total_timesteps": TOTAL_TIMESTEPS,
        "vf_coef": VF_COEF,
    }
