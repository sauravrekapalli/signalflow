"""Batching, bootstrap, and parameter sharing. No SUMO.

The column layout is the whole of "experiences from all four agents go into
one update." GAE on one agent's block has to match GAE on that agent alone.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from signalflow.domain import ControllerName, DemandName, NetworkLayout
from signalflow.observe import (
    CELL_OBS_DIM,
    DENSITY_START,
    GREEN_ELAPSED,
    GRID_OBS_DIM,
    N_CELLS,
    N_STREET_CELLS,
    NEIGHBOR_CELL_OBS_DIM,
    OBS_DIM,
    PHASE_EW,
    PHASE_NS,
    PHASE_OBS_DIM,
    QUEUE_START,
    SIGNAL_DIM,
    SPEED_OBS_DIM,
    neighbor_observation,
)
from signalflow.ppo_config import discount_for_interval
from signalflow.ppo_grid import (
    GridPolicy,
    ReturnScale,
    _learn,
    _make_policy,
    agent_block,
    agent_columns,
    bootstrap_targets,
    grid_view,
    share_rewards,
    train_grid,
)
from signalflow.ppo_scratch import _update, generalized_advantage
from signalflow.scenarios import junction_ids, scenario

_AGENTS = junction_ids(NetworkLayout.GRID_2X2)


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
    shared = _make_policy(_AGENTS, True, False, (32, 32), seed=0)
    assert shared.modules()[0] is shared._nets["A0"]
    assert shared._nets["A0"] is shared._nets["B1"]
    zeros = np.zeros(OBS_DIM, dtype=np.float32)
    assert shared.action("A0", zeros) == shared.action("B1", zeros)

    separate = _make_policy(_AGENTS, False, False, (32, 32), seed=0)
    assert separate._nets["A0"] is not separate._nets["B1"]
    with torch.no_grad():
        separate._nets["A0"].policy_head.bias.copy_(torch.tensor([5.0, 0.0]))
        separate._nets["B1"].policy_head.bias.copy_(torch.tensor([0.0, 5.0]))
    assert separate.action("A0", zeros) != separate.action("B1", zeros)


def test_an_independent_update_does_not_change_the_other_intersection(tmp_path: Path) -> None:
    policy = _make_policy(_AGENTS, False, False, (32, 32), seed=1)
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
    policy = _make_policy(_AGENTS, True, False, (32, 32), seed=2)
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
    with pytest.raises(ValueError, match="grid layout"):
        train_grid(
            single,
            tmp_path,
            ControllerName.PPO_SHARED,
            total_timesteps=64,
            n_envs=1,
            n_steps=64,
            batch_size=64,
        )


def test_return_scale_clips_and_keeps_the_sign() -> None:
    scale = ReturnScale(1, 1, shared=True, gamma=0.0)
    assert scale.normalize(np.array([[-50.0]]), np.array([False])).item() == -10.0
    growing = ReturnScale(1, 1, shared=True, gamma=0.0)
    scaled = []
    for step in range(20):
        reward = -5.0 if step % 2 == 0 else -15.0
        scaled.append(float(growing.normalize(np.array([[reward]]), np.array([False])).item()))
    assert all(value < 0.0 for value in scaled)
    assert scaled[-1] > -10.0


def test_one_shared_std_and_one_std_per_agent() -> None:
    shared = ReturnScale(8, 2, shared=True, gamma=0.0)
    separate = ReturnScale(8, 2, shared=False, gamma=0.0)
    generator = np.random.default_rng(0)
    last_shared = last_separate = None
    for _ in range(40):
        reward = np.column_stack(
            [
                generator.uniform(-30.0, -10.0, size=8),
                generator.uniform(-0.3, -0.1, size=8),
            ]
        )
        done = np.zeros(8, dtype=bool)
        last_shared = shared.normalize(reward, done)
        last_separate = separate.normalize(reward, done)
    assert last_shared is not None and last_separate is not None
    quiet_shared = abs(last_shared[:, 1]).mean()
    quiet_separate = abs(last_separate[:, 1]).mean()
    assert quiet_separate > 5.0 * quiet_shared


def test_a_finished_episode_drops_its_return() -> None:
    carried = ReturnScale(1, 1, shared=True, gamma=0.99)
    reset = ReturnScale(1, 1, shared=True, gamma=0.99)
    reward = np.array([[10.0]])
    for _ in range(6):
        carried.normalize(reward, np.array([False]))
        reset.normalize(reward, np.array([False]))
    carried.normalize(reward, np.array([False]))
    reset.normalize(reward, np.array([True]))
    carried_next = float(carried.normalize(reward, np.array([False])).item())
    reset_next = float(reset.normalize(reward, np.array([False])).item())
    assert carried_next != pytest.approx(reset_next)


def test_a_checkpoint_round_trips_the_return_scale(tmp_path: Path) -> None:
    policy = _make_policy(_AGENTS, True, False, (8,), 0)
    policy.return_scale = {
        "clip": 10.0,
        "count": [3.0],
        "gamma": 0.99,
        "mean": [-1.5],
        "shared": True,
        "var": [4.0],
    }
    path = tmp_path / "seed.pt"
    policy.save(path)
    loaded = GridPolicy.load(path)
    assert loaded.return_scale == policy.return_scale
    bare = _make_policy(_AGENTS, True, False, (8,), 0)
    bare_path = tmp_path / "bare.pt"
    bare.save(bare_path)
    assert GridPolicy.load(bare_path).return_scale is None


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


def test_forced_decisions_are_left_out_of_the_policy_loss_but_not_the_value_loss() -> None:
    def updated(can_switch: np.ndarray | None, forced_action: int) -> dict[str, torch.Tensor]:
        policy = _make_policy(_AGENTS, True, False, (8,), 0)
        columns = {key: agent_columns(value) for key, value in _fake_rollout(OBS_DIM).items()}
        count = columns["actions"].size
        mask = np.arange(count).reshape(columns["actions"].shape) % 2 == 0
        columns["actions"] = np.where(mask, columns["actions"], forced_action)
        if can_switch is not None:
            columns["can_switch"] = mask
        torch.manual_seed(0)
        _update(
            policy.modules()[0],
            torch.optim.Adam(policy.modules()[0].parameters(), lr=3e-3),
            columns,
            n_epochs=1,
            batch_size=count,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            gamma=0.99,
            gae_lambda=0.95,
            normalize_advantage=True,
        )
        return policy.modules()[0].policy_head.state_dict()

    masked = np.array(True)
    # What was asked for on a forced step cannot move the masked policy.
    assert torch.equal(updated(masked, 0)["weight"], updated(masked, 1)["weight"])
    assert not torch.equal(updated(None, 0)["weight"], updated(None, 1)["weight"])


def test_discount_keeps_its_horizon_in_seconds() -> None:
    assert discount_for_interval(5) == (0.99, 0.95)
    gamma, gae_lambda = discount_for_interval(2)
    assert gamma ** (10 / 2) == pytest.approx(0.99 ** (10 / 5))
    assert gae_lambda ** (10 / 2) == pytest.approx(0.95 ** (10 / 5))


def test_shared_rewards_add_the_weighted_neighbors() -> None:
    rewards = {"A0": -1.0, "A1": -2.0, "B0": -4.0}
    neighbors = {"A0": ("A1", "B0"), "A1": ("A0",), "B0": ("A0",)}
    assert share_rewards(rewards, neighbors, 0.5) == {"A0": -4.0, "A1": -2.5, "B0": -4.5}
    assert share_rewards(rewards, neighbors, 0.0) == rewards


def test_grid_critic_sees_the_whole_grid_and_the_policy_does_not(tmp_path: Path) -> None:
    policy = _make_policy(_AGENTS, True, False, (8,), 0, grid_critic=True)
    obs = np.random.default_rng(0).random((1, 4, OBS_DIM), dtype=np.float32)
    changed = obs.copy()
    changed[0, 3] += 1.0
    assert grid_view(obs).shape == (1, 4, policy.critic_dim)
    _actions, _log_probs, values = policy.act(grid_view(obs), True)
    _actions, _log_probs, moved = policy.act(grid_view(changed), True)
    assert values[0, 0] != moved[0, 0]
    net = policy.modules()[0]
    rows = [torch.as_tensor(grid_view(item)[0, 0]) for item in (obs, changed)]
    assert torch.equal(net.actor(rows[0][:OBS_DIM]), net.forward(rows[1])[0])
    # A saved policy acts on the local vector alone, on this grid or a larger one.
    policy.save(tmp_path / "seed-0.pt")
    loaded = GridPolicy.load(tmp_path / "seed-0.pt")
    moved_to = loaded.remount(junction_ids(NetworkLayout.GRID_3X3))
    assert moved_to.action("C2", obs[0, 0]) == policy.action("A0", obs[0, 0])


def _quarter_turn(obs: np.ndarray) -> np.ndarray:
    """The same traffic with northbound cars now eastbound, eastbound southbound, and so on."""

    turned = obs.copy()
    turned[[PHASE_NS, PHASE_EW]] = obs[[PHASE_EW, PHASE_NS]]
    for start, stop in (
        (DENSITY_START, QUEUE_START),
        (QUEUE_START, GREEN_ELAPSED),
        (GRID_OBS_DIM, PHASE_OBS_DIM),
        (PHASE_OBS_DIM, CELL_OBS_DIM),
        (NEIGHBOR_CELL_OBS_DIM, SPEED_OBS_DIM),
    ):
        turned[start:stop] = np.roll(obs[start:stop].reshape(4, -1), 1, axis=0).reshape(-1)
    signals = turned[GRID_OBS_DIM:PHASE_OBS_DIM].reshape(4, SIGNAL_DIM)
    signals[:, :2] = signals[:, 1::-1].copy()
    # The neighbors turn, and so do the approaches of each neighbor.
    around = slice(CELL_OBS_DIM, NEIGHBOR_CELL_OBS_DIM)
    streets = obs[around].reshape(-1, 4, N_STREET_CELLS)
    turned[around] = np.roll(np.roll(streets, 1, axis=0), 1, axis=1).reshape(-1)
    return turned


@pytest.mark.parametrize(
    ("neighbor_cells", "lane_speeds"), [(False, False), (True, False), (True, True)]
)
def test_the_approach_network_turns_with_the_grid(
    tmp_path: Path, neighbor_cells: bool, lane_speeds: bool
) -> None:
    policy = _make_policy(
        _AGENTS,
        True,
        True,
        (8, 8),
        0,
        neighbor_phase=True,
        lane_cells=True,
        neighbor_cells=neighbor_cells,
        lane_speeds=lane_speeds,
        approach_net=True,
    )
    obs = np.random.default_rng(0).random(policy.obs_dim, dtype=np.float32)
    obs[[PHASE_NS, PHASE_EW]] = (1.0, 0.0)
    rows = torch.as_tensor(np.stack([obs, _quarter_turn(obs)]))
    net = policy.modules()[0]
    log_prob, _entropy, values = net.evaluate(rows, torch.tensor([PHASE_NS, PHASE_EW]))
    assert log_prob[0].item() == pytest.approx(log_prob[1].item())
    assert log_prob[0].item() != pytest.approx(math.log(0.5), abs=1e-9)
    assert values[0].item() == pytest.approx(values[1].item())
    # A car on any approach, near the stop line or on the street before it, changes the choice.
    seen = [PHASE_OBS_DIM + slot * N_CELLS + cell for slot in range(4) for cell in (0, N_CELLS - 1)]
    if neighbor_cells:
        # So does a car at any neighbor, unless it is on the street that leads here. Those
        # cars are already on this junction's own approach.
        seen += [
            CELL_OBS_DIM + (4 * neighbor + slot) * N_STREET_CELLS
            for neighbor in range(4)
            for slot in range(4)
            if slot != (neighbor + 2) % 4
        ]
    if lane_speeds:
        seen += [NEIGHBOR_CELL_OBS_DIM + slot * N_CELLS for slot in range(4)]
    for position in seen:
        moved = rows[0].clone()
        moved[position] += 1.0
        changed, _entropy, _value = net.evaluate(moved[None], torch.tensor([PHASE_NS]))
        assert changed.item() != log_prob[0].item()
    policy.save(tmp_path / "seed-0.pt")
    loaded = GridPolicy.load(tmp_path / "seed-0.pt").remount(junction_ids(NetworkLayout.GRID_3X3))
    batch = np.stack([obs] * 9)[None]
    assert loaded.act(batch, True)[2][0, 8] == pytest.approx(values[0].item())
