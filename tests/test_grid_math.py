"""Batching, bootstrap, and parameter sharing. No SUMO.

The column layout is the whole of "experiences from all four agents go into
one update." GAE on one agent's block has to match GAE on that agent alone.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from signalflow.domain import ControllerName, DemandName, NetworkLayout
from signalflow.observe import GRID_OBS_DIM, OBS_DIM, neighbor_observation
from signalflow.ppo_grid import (
    GridPolicy,
    _learn,
    _make_policy,
    agent_block,
    agent_columns,
    bootstrap_targets,
    train_grid,
)
from signalflow.ppo_scratch import _update, generalized_advantage
from signalflow.scenarios import scenario


def test_neighbor_block_keeps_the_local_vector_and_zeros_a_missing_side() -> None:
    local = np.linspace(0.0, 1.0, OBS_DIM, dtype=np.float32)
    north = (0.1, 0.2, 0.3, 0.4)
    vector = neighbor_observation(local, (north, None, None, None))
    assert vector.shape == (GRID_OBS_DIM,)
    assert vector[:OBS_DIM] == pytest.approx(local)
    assert vector[OBS_DIM : OBS_DIM + 4] == pytest.approx(north)
    assert vector[OBS_DIM + 4 :] == pytest.approx(0.0)


def test_agent_columns_keep_each_rollout_intact() -> None:
    # Two envs, two agents, three steps. Agent 1's reward is 1. Agent 0's is 0.
    rewards = np.zeros((3, 2, 2))
    rewards[:, :, 1] = 1.0
    columns = agent_columns(rewards)
    assert agent_block(columns, 0, 2) == pytest.approx(rewards[:, :, 0])
    assert agent_block(columns, 1, 2) == pytest.approx(rewards[:, :, 1])
    values = np.full_like(rewards, 0.5)
    bootstrap = np.zeros_like(rewards)
    bootstrap[:-1] = 0.5
    continues = np.ones_like(rewards)
    continues[-1] = 0.0
    together, _returns = generalized_advantage(
        agent_columns(rewards),
        agent_columns(values),
        agent_columns(bootstrap),
        agent_columns(continues),
        0.5,
        0.5,
    )
    alone, _returns = generalized_advantage(
        rewards[:, :, 1], values[:, :, 1], bootstrap[:, :, 1], continues[:, :, 1], 0.5, 0.5
    )
    assert agent_block(together, 1, 2) == pytest.approx(alone)
    assert agent_block(together, 0, 2) != pytest.approx(alone)


def test_truncation_bootstraps_and_termination_does_not() -> None:
    final = np.array([[2.0, 3.0], [4.0, 5.0]])
    targets = bootstrap_targets(
        np.array([True, False]),
        np.array([False, True]),
        final,
    )
    assert targets[0] == pytest.approx([0.0, 0.0])
    assert targets[1] == pytest.approx([4.0, 5.0])
    with pytest.raises(ValueError):
        bootstrap_targets(np.array([True]), np.array([True]), final[:1])


def test_shared_policy_is_one_module_and_independent_policies_are_not() -> None:
    shared = _make_policy(True, False, (32, 32), seed=0)
    assert shared.modules()[0] is shared._nets["A0"]
    assert shared._nets["A0"] is shared._nets["B1"]
    zeros = np.zeros(OBS_DIM, dtype=np.float32)
    assert shared.action("A0", zeros) == shared.action("B1", zeros)

    separate = _make_policy(False, False, (32, 32), seed=0)
    assert separate._nets["A0"] is not separate._nets["B1"]
    with torch.no_grad():
        separate._nets["A0"].policy_head.bias.copy_(torch.tensor([5.0, 0.0]))
        separate._nets["B1"].policy_head.bias.copy_(torch.tensor([0.0, 5.0]))
    assert separate.action("A0", zeros) != separate.action("B1", zeros)


def test_an_independent_update_does_not_change_the_other_intersection(tmp_path: Path) -> None:
    policy = _make_policy(False, False, (32, 32), seed=1)
    batch = _fake_rollout(OBS_DIM)
    before = {
        agent: {key: value.clone() for key, value in net.state_dict().items()}
        for agent, net in policy._nets.items()
    }
    columns = {key: agent_columns(value) for key, value in batch.items()}
    sliced = {key: agent_block(value, 0, 4) for key, value in columns.items()}
    optimizer = torch.optim.Adam(policy._nets["A0"].parameters(), lr=3e-4, eps=1e-5)
    _update(
        policy._nets["A0"],
        optimizer,
        sliced,
        n_epochs=1,
        batch_size=4,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        normalize_advantage=True,
    )
    for key, value in before["B1"].items():
        assert torch.equal(value, policy._nets["B1"].state_dict()[key])
    updated = policy._nets["A0"].state_dict()
    assert any(not torch.equal(before["A0"][key], updated[key]) for key in before["A0"])
    saved = tmp_path / "seed-0.pt"
    policy.save(saved)
    loaded = GridPolicy.load(saved)
    assert loaded.action("A0", np.zeros(OBS_DIM, dtype=np.float32)) == policy.action(
        "A0", np.zeros(OBS_DIM, dtype=np.float32)
    )


def test_a_shared_update_consumes_every_agents_columns() -> None:
    policy = _make_policy(True, False, (32, 32), seed=2)
    batch = _fake_rollout(OBS_DIM)
    columns = agent_columns(batch["rewards"])
    assert columns.shape[1] == 2 * 4
    optimizer = torch.optim.Adam(policy.modules()[0].parameters(), lr=3e-4, eps=1e-5)
    stats = _learn(
        policy,
        {agent: optimizer for agent in policy.agents},
        batch,
        n_epochs=1,
        batch_size=16,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        gamma=0.99,
        gae_lambda=0.95,
        normalize_advantage=True,
    )
    assert "approx_kl" in stats
    assert "clip_fraction" in stats


def test_grid_training_refuses_one_intersection(tmp_path: Path) -> None:
    single = scenario(NetworkLayout.SINGLE, DemandName.BALANCED)
    with pytest.raises(ValueError, match="2x2"):
        train_grid(
            single,
            tmp_path,
            ControllerName.PPO_SHARED,
            total_timesteps=64,
            n_envs=1,
            n_steps=64,
            batch_size=64,
        )


def _fake_rollout(obs_dim: int) -> dict[str, np.ndarray]:
    # 2 steps x 2 envs x 4 agents. Independent blocks have 4 samples. The
    # shared batch has 16, which is what the shared test steps on.
    generator = np.random.default_rng(0)
    shape = (2, 2, 4)
    return {
        "actions": generator.integers(0, 2, size=shape),
        "bootstrap": generator.normal(size=shape),
        "continues": np.array([[[1, 1, 1, 1], [1, 1, 1, 1]], [[0, 0, 0, 0], [0, 0, 0, 0]]]),
        "log_probs": np.zeros(shape),
        "observations": generator.random((2, 2, 4, obs_dim), dtype=np.float32),
        "rewards": generator.normal(size=shape),
        "values": generator.normal(size=shape),
    }
