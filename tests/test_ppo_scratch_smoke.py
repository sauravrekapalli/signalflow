"""A short from-scratch PPO run on SUMO: train, checkpoint, tripinfo, record.

The budget is a few dozen steps on a short horizon. It is not the published
agent, and it is not required to beat a baseline.
"""

from pathlib import Path

from signalflow.curves import plot_scenario, read_curve
from signalflow.domain import ControllerName, DemandName, EvalSeed, NetworkLayout, TrainSeed
from signalflow.harness import evaluate_controller, save_evaluation
from signalflow.metrics import summarize
from signalflow.policy import run_policy_episode
from signalflow.ppo_scratch import ScratchPolicy, train_scratch
from signalflow.records import read_record
from signalflow.scenarios import scenario

_HORIZON_S = 180
_INSERT_END_S = 40


def _short():
    return scenario(
        NetworkLayout.SINGLE,
        DemandName.BALANCED,
        horizon_s=_HORIZON_S,
        insert_end_s=_INSERT_END_S,
    )


def test_scratch_trains_and_records_a_held_out_episode(tmp_path: Path) -> None:
    spec = _short()
    checkpoints = train_scratch(
        spec,
        tmp_path / "checkpoints",
        algorithm_seeds=(TrainSeed(0),),
        demand_pool=(TrainSeed(0), TrainSeed(1)),
        total_timesteps=128,
        n_envs=2,
        n_steps=64,
        batch_size=64,
        net_arch=(32, 32),
        decision_interval_s=5,
    )
    checkpoint = checkpoints[0]
    assert checkpoint.suffix == ".pt"
    assert checkpoint.is_file()
    curve_path = checkpoint.with_name("seed-0.curve.json")
    curve = read_curve(curve_path)
    assert curve["algorithm"] == "ppo_scratch"
    assert curve["algorithm_seed"] == 0
    assert len(curve["episodes"]) >= 1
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
    figure = tmp_path / "learning.png"
    plot_scenario([curve_path], figure, spec.name)
    assert figure.read_bytes().startswith(b"\x89PNG")

    model = ScratchPolicy.load(checkpoint)
    seed = EvalSeed(900_000_000)
    first = run_policy_episode(model, spec, seed, tmp_path / "run-a", decision_interval_s=5)
    second = run_policy_episode(model, spec, seed, tmp_path / "run-b", decision_interval_s=5)
    assert first == second
    metrics = summarize(first)
    assert metrics.complete
    assert metrics.throughput > 0

    record = evaluate_controller(
        ControllerName.PPO_SCRATCH,
        spec,
        (seed,),
        tmp_path / "eval",
        checkpoints=(checkpoint,),
    )
    assert record.controller == "ppo_scratch"
    assert record.seeds == (seed.value,)
    assert record.summary.over == "training_seeds"
    assert record.runs[0].summary.over == "demand_seeds"
    assert record.summary.mean_time_loss_s == metrics.mean_time_loss_s
    assert len(record.config_hash) == 16
    out = tmp_path / "records" / record.scenario / "ppo_scratch.json"
    written = save_evaluation(record, tmp_path / "records")
    assert written == out
    assert read_record(written) == record
