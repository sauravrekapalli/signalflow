"""Result records render the table. The numbers are not typed twice."""

import json

import pytest

from signalflow.records import (
    SCHEMA,
    EvalRecord,
    SeedEntry,
    SpreadBlock,
    TrainingRun,
    experiment_hash,
    read_record,
    render_table,
    render_training_seeds,
    write_record,
)


def _block(**overrides: object) -> SpreadBlock:
    values = {
        "n": 5,
        "over": "demand_seeds",
        "mean_time_loss_s": 7.525,
        "std_time_loss_s": 0.256,
        "ci95_low_s": 7.207,
        "ci95_high_s": 7.842,
        "mean_p95_time_loss_s": 18.15,
        "std_p95_time_loss_s": 0.548,
        "mean_throughput": 1057.2,
        "std_throughput": 32.081,
    }
    values.update(overrides)
    return SpreadBlock(**values)  # type: ignore[arg-type]


def _record() -> EvalRecord:
    return EvalRecord(
        schema=SCHEMA,
        controller="fixed_tuned",
        scenario="single-balanced",
        seeds=(900_000_000, 900_000_001),
        git_commit="abc123",
        config_hash="0123456789abcdef",
        config={"controller": "fixed_tuned"},
        per_seed=(
            SeedEntry(900_000_000, 7.1, 18.0, 1000, 0, 0, 0),
            SeedEntry(900_000_001, 7.4, 18.2, 1010, 0, 0, 0),
        ),
        runs=(),
        summary=_block(),
    )


def test_experiment_hash_ignores_key_order() -> None:
    left = experiment_hash({"b": 1, "a": [2, 3]})
    right = experiment_hash({"a": [2, 3], "b": 1})
    assert left == right
    assert len(left) == 16
    assert experiment_hash({"a": [3, 2], "b": 1}) != left


def test_record_round_trip(tmp_path) -> None:
    path = tmp_path / "single-balanced" / "fixed_tuned.json"
    write_record(_record(), path)
    loaded = read_record(path)
    assert loaded == _record()
    payload = json.loads(path.read_text())
    assert list(payload) == sorted(payload)


def test_table_is_rendered_from_the_record() -> None:
    ppo = EvalRecord(
        schema=SCHEMA,
        controller="ppo",
        scenario="single-balanced",
        seeds=(900_000_000,),
        git_commit="abc123",
        config_hash="fedcba9876543210",
        config={},
        per_seed=(),
        runs=(
            TrainingRun(
                algorithm_seed=0,
                checkpoint_sha256="deadbeef",
                per_seed=(SeedEntry(900_000_000, 8.0, 20.0, 1000, 0, 0, 0),),
                summary=_block(
                    n=1,
                    mean_time_loss_s=8.0,
                    std_time_loss_s=0.0,
                    ci95_low_s=8.0,
                    ci95_high_s=8.0,
                    mean_p95_time_loss_s=20.0,
                    std_p95_time_loss_s=0.0,
                    mean_throughput=1000.0,
                    std_throughput=0.0,
                ),
            ),
        ),
        summary=_block(
            n=3,
            over="training_seeds",
            mean_time_loss_s=8.25,
            std_time_loss_s=0.2,
            ci95_low_s=7.7,
            ci95_high_s=8.8,
            mean_p95_time_loss_s=20.0,
            std_p95_time_loss_s=0.1,
            mean_throughput=1000.0,
            std_throughput=0.0,
        ),
    )
    table = render_table([ppo, _record()])
    assert table.splitlines()[2].startswith("| single-balanced | fixed_tuned | 7.525 |")
    assert "| single-balanced | ppo | 8.250 | 0.200 | 7.700 to 8.800 |" in table
    assert "3 training seeds" in table
    assert "5 demand seeds" in table
    seeds = render_training_seeds([ppo, _record()])
    assert "| single-balanced | ppo | 0 | 8.000 |" in seeds
    assert "fixed_tuned" not in seeds


def test_unknown_spread_is_rejected() -> None:
    with pytest.raises(ValueError, match="spread"):
        _block(over="vehicles")
