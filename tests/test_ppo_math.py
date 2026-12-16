"""GAE, the clipped surrogate, and truncation bootstrapping.

The expected numbers are written out. They are not computed by a second copy
of the implementation.
"""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from signalflow.ppo_scratch import (
    explained_variance,
    generalized_advantage,
    policy_loss,
    value_loss,
)

_GAMMA = 0.5
_LAMBDA = 0.5


def test_gae_matches_a_three_step_hand_calculation() -> None:
    # δ_t = r_t + γ b_t - V_t
    # A_t = δ_t + γ λ c_t A_{t+1}
    # t=2 terminates, so b_2 = 0 and c_2 = 0. δ_2 = 1 + 0.5*0 - 0.5 = 0.5, A_2 = 0.5
    # t=1 continues. δ_1 = 1 + 0.5*0.5 - 0.5 = 0.75
    # A_1 = 0.75 + 0.5*0.5*0.5 = 0.875
    # t=0 continues. δ_0 = 0.75, A_0 = 0.75 + 0.25*0.875 = 0.96875
    rewards = np.array([1.0, 1.0, 1.0])
    values = np.array([0.5, 0.5, 0.5])
    bootstrap = np.array([0.5, 0.5, 0.0])
    continues = np.array([1.0, 1.0, 0.0])
    advantages, returns = generalized_advantage(
        rewards, values, bootstrap, continues, _GAMMA, _LAMBDA
    )
    assert advantages == pytest.approx([0.96875, 0.875, 0.5])
    assert returns == pytest.approx([1.46875, 1.375, 1.0])


def test_truncation_bootstraps_and_a_true_terminal_does_not() -> None:
    rewards = np.array([1.0, 1.0, 1.0])
    values = np.array([0.5, 0.5, 0.5])
    continues = np.array([1.0, 1.0, 0.0])
    terminal = np.array([0.5, 0.5, 0.0])
    # V(s_T) = 2 on the time limit. δ_2 = 1 + 0.5*2 - 0.5 = 1.5
    # A_1 = 0.75 + 0.25*1.5 = 1.125
    # A_0 = 0.75 + 0.25*1.125 = 1.03125
    truncated = np.array([0.5, 0.5, 2.0])
    terminal_adv, _returns = generalized_advantage(
        rewards, values, terminal, continues, _GAMMA, _LAMBDA
    )
    truncated_adv, _returns = generalized_advantage(
        rewards, values, truncated, continues, _GAMMA, _LAMBDA
    )
    assert terminal_adv[2] == pytest.approx(0.5)
    assert truncated_adv == pytest.approx([1.03125, 1.125, 1.5])
    assert truncated_adv[2] != pytest.approx(terminal_adv[2])


def test_advantage_does_not_cross_an_episode_boundary() -> None:
    # Two one-step episodes, both true terminals. If the carry leaked,
    # A_0 would be 1 + 0.25*1 = 1.25 instead of 1.
    rewards = np.array([1.0, 1.0])
    values = np.array([0.0, 0.0])
    bootstrap = np.array([0.0, 0.0])
    continues = np.array([0.0, 0.0])
    advantages, _returns = generalized_advantage(
        rewards, values, bootstrap, continues, _GAMMA, _LAMBDA
    )
    assert advantages == pytest.approx([1.0, 1.0])


def test_clip_binds_only_on_the_pessimistic_side() -> None:
    # ratio 2 is clipped to 1.2. ratio 0.5 is clipped to 0.8.
    # min(r A, clip(r) A) is [1.2, -2, 0.5, -0.8]. Mean -0.275. Loss is 0.275.
    # Every ratio here leaves [0.8, 1.2], so the clip fraction is 1.
    ratio = torch.tensor([2.0, 2.0, 0.5, 0.5])
    advantage = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss, fraction = policy_loss(ratio, advantage, clip_eps=0.2)
    assert float(loss) == pytest.approx(0.275)
    assert float(fraction) == pytest.approx(1.0)
    inside, inside_fraction = policy_loss(torch.tensor([1.0, 1.1]), torch.tensor([1.0, 1.0]), 0.2)
    assert float(inside) == pytest.approx(-1.05)
    assert float(inside_fraction) == pytest.approx(0.0)


def test_value_clip_limits_how_far_the_prediction_can_move() -> None:
    values = torch.tensor([10.0])
    old = torch.tensor([0.0])
    returns = torch.tensor([10.0])
    clipped = value_loss(values, returns, old_values=old, clip=0.2)
    unclipped = value_loss(values, returns)
    assert float(unclipped) == pytest.approx(0.0)
    assert float(clipped) == pytest.approx((0.2 - 10.0) ** 2)


def test_explained_variance_of_a_perfect_fit_is_one() -> None:
    returns = np.array([1.0, 3.0, 5.0])
    assert explained_variance(returns, returns) == pytest.approx(1.0)
    assert explained_variance(np.zeros(3), np.zeros(3)) == 0.0


def test_scratch_module_does_not_import_stable_baselines3() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "signalflow" / "ppo_scratch.py"
    tree = ast.parse(path.read_text())
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert all("stable_baselines3" not in name for name in imported)
