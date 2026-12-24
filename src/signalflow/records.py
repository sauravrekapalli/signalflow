"""Held-out result records.

One JSON file is one controller on one scenario. The markdown table is rendered
from those files. A number that is not in a record does not go in the table.

The config hash covers the experiment identity: scenario, seeds, controller
settings, SUMO version, and, for PPO, the checkpoint bytes. It does not cover
the measured delay or the git commit. The commit is stored beside the hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = 1

_CONTROLLER_ORDER: dict[str, float] = {
    "fixed_time": 0,
    "fixed_tuned": 1,
    "fixed_switching": 1.5,
    "max_pressure": 2,
    "random": 3,
    "ppo": 4,
    "ppo_scratch": 5,
    "ppo_independent": 6,
    "ppo_shared": 7,
    "ppo_neighbors": 8,
    "ppo_shared_zeroshot_grid_2x2": 9,
    "ppo_neighbors_zeroshot_grid_2x2": 10,
}

_SPREAD_LABEL = {
    "demand_seeds": "demand seeds",
    "training_seeds": "training seeds",
}


@dataclass(frozen=True, slots=True)
class SeedEntry:
    seed: int
    mean_time_loss_s: float | None
    p95_time_loss_s: float | None
    throughput: int
    unfinished: int
    teleports: int
    removed: int


@dataclass(frozen=True, slots=True)
class SpreadBlock:
    """Mean and spread. Delay is empty when any contributing run was incomplete."""

    n: int
    over: str
    mean_time_loss_s: float | None
    std_time_loss_s: float | None
    ci95_low_s: float | None
    ci95_high_s: float | None
    mean_p95_time_loss_s: float | None
    std_p95_time_loss_s: float | None
    mean_throughput: float
    std_throughput: float

    def __post_init__(self) -> None:
        if self.over not in _SPREAD_LABEL:
            raise ValueError(f"unknown spread kind {self.over!r}")


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """One PPO training seed, scored on the held-out demand seeds."""

    algorithm_seed: int
    checkpoint_sha256: str
    per_seed: tuple[SeedEntry, ...]
    summary: SpreadBlock


@dataclass(frozen=True, slots=True)
class EvalRecord:
    schema: int
    controller: str
    scenario: str
    seeds: tuple[int, ...]
    git_commit: str
    config_hash: str
    config: dict[str, Any]
    per_seed: tuple[SeedEntry, ...]
    runs: tuple[TrainingRun, ...]
    summary: SpreadBlock

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported record schema {self.schema}")
        if self.summary.over not in _SPREAD_LABEL:
            raise ValueError(f"unknown spread kind {self.summary.over!r}")
        if len(self.config_hash) != 16:
            raise ValueError("config_hash is 16 hex characters")
        if not self.git_commit:
            raise ValueError("git_commit is required")

    @property
    def over(self) -> str:
        return self.summary.over


def experiment_hash(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_record(record: EvalRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _record_dict(record)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_record(path: Path) -> EvalRecord:
    payload = json.loads(path.read_text())
    return _record_from_dict(payload)


def load_records(directory: Path) -> tuple[EvalRecord, ...]:
    paths = sorted(directory.rglob("*.json"))
    return tuple(read_record(path) for path in paths)


def render_table(records: tuple[EvalRecord, ...] | list[EvalRecord]) -> str:
    """Markdown table. PPO's interval is across training seeds. Baselines use demand seeds."""

    ordered = sorted(
        records,
        key=lambda record: (record.scenario, _controller_rank(record.controller)),
    )
    lines = [
        "| Scenario | Controller | Mean delay (s) | std | 95% CI "
        "| Mean p95 (s) | std p95 | Mean throughput | std throughput | Spread across |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for record in ordered:
        block = record.summary
        lines.append(
            "| "
            + " | ".join(
                (
                    record.scenario,
                    record.controller,
                    _fmt(block.mean_time_loss_s),
                    _fmt(block.std_time_loss_s),
                    _ci(block.ci95_low_s, block.ci95_high_s),
                    _fmt(block.mean_p95_time_loss_s),
                    _fmt(block.std_p95_time_loss_s),
                    _fmt(block.mean_throughput),
                    _fmt(block.std_throughput),
                    f"{block.n} {_SPREAD_LABEL[block.over]}",
                )
            )
            + " |"
        )
    return "\n".join(lines)


def render_training_seeds(records: tuple[EvalRecord, ...] | list[EvalRecord]) -> str:
    """One row per learned checkpoint. The mean is across the held-out demand seeds."""

    lines = [
        "| Scenario | Controller | Training seed | Mean delay (s) | std | 95% CI "
        "| Mean p95 (s) | Mean throughput |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    found = False
    for record in sorted(
        records,
        key=lambda item: (
            item.scenario,
            _controller_rank(item.controller),
        ),
    ):
        if not record.runs:
            continue
        for run in record.runs:
            found = True
            block = run.summary
            lines.append(
                "| "
                + " | ".join(
                    (
                        record.scenario,
                        record.controller,
                        str(run.algorithm_seed),
                        _fmt(block.mean_time_loss_s),
                        _fmt(block.std_time_loss_s),
                        _ci(block.ci95_low_s, block.ci95_high_s),
                        _fmt(block.mean_p95_time_loss_s),
                        _fmt(block.mean_throughput),
                    )
                )
                + " |"
            )
    if not found:
        return ""
    return "\n".join(lines)


def _controller_rank(name: str) -> float:
    return _CONTROLLER_ORDER.get(name, len(_CONTROLLER_ORDER))


def _fmt(value: float | None) -> str:
    if value is None:
        return "undefined"
    return f"{value:.3f}"


def _ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "undefined"
    return f"{low:.3f} to {high:.3f}"


def _record_dict(record: EvalRecord) -> dict[str, Any]:
    return {
        "schema": record.schema,
        "controller": record.controller,
        "scenario": record.scenario,
        "seeds": list(record.seeds),
        "git_commit": record.git_commit,
        "config_hash": record.config_hash,
        "config": record.config,
        "per_seed": [_seed_dict(entry) for entry in record.per_seed],
        "runs": [_run_dict(run) for run in record.runs],
        "summary": _spread_dict(record.summary),
    }


def _seed_dict(entry: SeedEntry) -> dict[str, Any]:
    return {
        "seed": entry.seed,
        "mean_time_loss_s": entry.mean_time_loss_s,
        "p95_time_loss_s": entry.p95_time_loss_s,
        "throughput": entry.throughput,
        "unfinished": entry.unfinished,
        "teleports": entry.teleports,
        "removed": entry.removed,
    }


def _spread_dict(block: SpreadBlock) -> dict[str, Any]:
    return {
        "n": block.n,
        "over": block.over,
        "mean_time_loss_s": block.mean_time_loss_s,
        "std_time_loss_s": block.std_time_loss_s,
        "ci95_low_s": block.ci95_low_s,
        "ci95_high_s": block.ci95_high_s,
        "mean_p95_time_loss_s": block.mean_p95_time_loss_s,
        "std_p95_time_loss_s": block.std_p95_time_loss_s,
        "mean_throughput": block.mean_throughput,
        "std_throughput": block.std_throughput,
    }


def _run_dict(run: TrainingRun) -> dict[str, Any]:
    return {
        "algorithm_seed": run.algorithm_seed,
        "checkpoint_sha256": run.checkpoint_sha256,
        "per_seed": [_seed_dict(entry) for entry in run.per_seed],
        "summary": _spread_dict(run.summary),
    }


def _record_from_dict(payload: dict[str, Any]) -> EvalRecord:
    summary = _spread_from_dict(payload["summary"])
    return EvalRecord(
        schema=int(payload["schema"]),
        controller=str(payload["controller"]),
        scenario=str(payload["scenario"]),
        seeds=tuple(int(seed) for seed in payload["seeds"]),
        git_commit=str(payload["git_commit"]),
        config_hash=str(payload["config_hash"]),
        config=dict(payload["config"]),
        per_seed=tuple(_seed_from_dict(entry) for entry in payload["per_seed"]),
        runs=tuple(_run_from_dict(run) for run in payload["runs"]),
        summary=summary,
    )


def _seed_from_dict(payload: dict[str, Any]) -> SeedEntry:
    return SeedEntry(
        seed=int(payload["seed"]),
        mean_time_loss_s=_optional_float(payload["mean_time_loss_s"]),
        p95_time_loss_s=_optional_float(payload["p95_time_loss_s"]),
        throughput=int(payload["throughput"]),
        unfinished=int(payload["unfinished"]),
        teleports=int(payload["teleports"]),
        removed=int(payload["removed"]),
    )


def _spread_from_dict(payload: dict[str, Any]) -> SpreadBlock:
    over = str(payload["over"])
    if over not in _SPREAD_LABEL:
        raise ValueError(f"unknown spread kind {over!r}")
    mean_throughput = payload["mean_throughput"]
    if mean_throughput is None:
        raise ValueError("throughput is recorded even when delay is not")
    return SpreadBlock(
        n=int(payload["n"]),
        over=over,
        mean_time_loss_s=_optional_float(payload["mean_time_loss_s"]),
        std_time_loss_s=_optional_float(payload["std_time_loss_s"]),
        ci95_low_s=_optional_float(payload["ci95_low_s"]),
        ci95_high_s=_optional_float(payload["ci95_high_s"]),
        mean_p95_time_loss_s=_optional_float(payload["mean_p95_time_loss_s"]),
        std_p95_time_loss_s=_optional_float(payload["std_p95_time_loss_s"]),
        mean_throughput=float(mean_throughput),
        std_throughput=float(payload["std_throughput"]),
    )


def _run_from_dict(payload: dict[str, Any]) -> TrainingRun:
    return TrainingRun(
        algorithm_seed=int(payload["algorithm_seed"]),
        checkpoint_sha256=str(payload["checkpoint_sha256"]),
        per_seed=tuple(_seed_from_dict(entry) for entry in payload["per_seed"]),
        summary=_spread_from_dict(payload["summary"]),
    )


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)  # type: ignore[arg-type]
