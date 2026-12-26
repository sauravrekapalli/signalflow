"""A short shared-policy run on the 2x2: train, checkpoint, tripinfo, record.

The budget is one rollout on a short horizon. It is not the published agent.
"""

from pathlib import Path

from signalflow.curves import read_curve
from signalflow.domain import ControllerName, DemandName, EvalSeed, NetworkLayout, TrainSeed
from signalflow.harness import evaluate_controller
from signalflow.metrics import summarize
from signalflow.ppo_grid import GridOptions, GridPolicy, run_grid_episode, train_grid
from signalflow.scenarios import scenario

# 240 s, not 180. One update on the time-loss reward can hold a green long
# enough that a vehicle departing at 35 s is still inside the grid at 180 s.
_HORIZON_S = 240
_INSERT_END_S = 40


def test_shared_trains_and_records_a_held_out_episode(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.GRID_2X2,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )
    checkpoints = train_grid(
        spec,
        tmp_path / "checkpoints",
        ControllerName.PPO_SHARED,
        algorithm_seeds=(TrainSeed(0),),
        demand_pool=(TrainSeed(0), TrainSeed(1)),
        total_timesteps=64,
        n_envs=1,
        n_steps=64,
        batch_size=64,
        net_arch=(32, 32),
        decision_interval_s=5,
    )
    checkpoint = checkpoints[0]
    assert checkpoint.suffix == ".pt"
    curve = read_curve(checkpoint.with_name("seed-0.curve.json"))
    assert curve["algorithm"] == "ppo_shared"
    assert curve["episodes"]
    assert "waiting_mean" in curve["episodes"][0]
    update = curve["updates"][0]
    for key in (
        "approx_kl",
        "clip_fraction",
        "entropy",
        "explained_variance",
        "policy_loss",
        "value_loss",
    ):
        assert key in update

    policy = GridPolicy.load(checkpoint)
    seed = EvalSeed(900_000_000)
    first = run_grid_episode(policy, spec, seed, tmp_path / "run-a", decision_interval_s=5)
    second = run_grid_episode(policy, spec, seed, tmp_path / "run-b", decision_interval_s=5)
    assert first == second
    metrics = summarize(first)
    assert metrics.complete
    assert metrics.throughput > 0

    record = evaluate_controller(
        ControllerName.PPO_SHARED,
        spec,
        (seed,),
        tmp_path / "eval",
        checkpoints=(checkpoint,),
    )
    assert record.controller == "ppo_shared"
    assert record.summary.over == "training_seeds"
    assert record.runs[0].summary.over == "demand_seeds"
    assert record.summary.mean_time_loss_s == metrics.mean_time_loss_s
    assert len(record.config_hash) == 16


def test_every_trainer_option_together_trains_and_runs(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED, horizon_s=60, insert_end_s=20)
    checkpoint = train_grid(
        spec,
        tmp_path / "checkpoints",
        ControllerName.PPO_NEIGHBORS,
        algorithm_seeds=(TrainSeed(0),),
        demand_pool=(TrainSeed(0),),
        total_timesteps=40,
        n_envs=1,
        n_steps=40,
        batch_size=40,
        decision_interval_s=2,
        options=GridOptions(
            neighbor_phase=True, skip_forced=True, neighbor_reward=0.5, grid_critic=True
        ),
    )[0]
    record = evaluate_controller(
        ControllerName.PPO_NEIGHBORS,
        spec,
        (EvalSeed(900_000_000),),
        checkpoints=(checkpoint,),
        work_dir=tmp_path / "eval",
        label="ppo_everything",
    )
    assert record.controller == "ppo_everything"
    row = record.config["settings"]["checkpoints"][0]
    assert row["decision_interval_s"] == 2
    assert row["options"]["neighbor_reward"] == 0.5


def test_the_approach_network_trains_and_runs_on_a_larger_grid(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED, horizon_s=60, insert_end_s=20)
    checkpoint = train_grid(
        spec,
        tmp_path / "checkpoints",
        ControllerName.PPO_NEIGHBORS,
        algorithm_seeds=(TrainSeed(0),),
        demand_pool=(TrainSeed(0),),
        total_timesteps=60,
        n_envs=1,
        n_steps=60,
        batch_size=60,
        decision_interval_s=1,
        options=GridOptions(
            neighbor_phase=True,
            skip_forced=True,
            lane_cells=True,
            neighbor_cells=True,
            lane_speeds=True,
            approach_net=True,
        ),
    )[0]
    for layout in (NetworkLayout.GRID_2X2, NetworkLayout.GRID_3X3):
        record = evaluate_controller(
            ControllerName.PPO_NEIGHBORS,
            scenario(layout, DemandName.BALANCED, horizon_s=60, insert_end_s=20),
            (EvalSeed(900_000_000),),
            checkpoints=(checkpoint,),
            work_dir=tmp_path / layout.value,
            allow_transfer=layout is NetworkLayout.GRID_3X3,
        )
        assert record.config["settings"]["checkpoints"][0]["options"]["approach_net"] is True
