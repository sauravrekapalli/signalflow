"""Evaluate one controller on held-out seeds and write a result record.

Baselines go through the same episode functions as Milestone 2. A PPO
checkpoint is stepped inside ``SignalEnv``. Either way the record's delay is
tripinfo ``timeLoss``, not the training reward.

The seed check runs before a directory is created and before SUMO starts.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    YELLOW_S,
    ControllerName,
    EvalSeed,
    NetworkLayout,
    Scenario,
    SeedScore,
)
from signalflow.evaluate import BASELINE_CONTROLLERS, score_episode
from signalflow.metrics import summarize
from signalflow.observe import OBS_DIM, grid_obs_dim
from signalflow.policy import load_policy, run_policy_episode
from signalflow.records import (
    SCHEMA,
    EvalRecord,
    SeedEntry,
    SpreadBlock,
    TrainingRun,
    experiment_hash,
    sha256_file,
    write_record,
)
from signalflow.runner import git_commit, sumo_version
from signalflow.scenarios import GREEN_S, rate_rows
from signalflow.scoring import aggregate, spread
from signalflow.tuned_plans import switching_plans, tuned_plan

_OVER_DEMAND = "demand_seeds"
_OVER_TRAINING = "training_seeds"


def evaluate_controller(
    kind: ControllerName,
    scenario: Scenario,
    seeds: tuple[EvalSeed, ...],
    work_dir: Path,
    *,
    checkpoints: tuple[Path, ...] = (),
    deterministic: bool = True,
    allow_transfer: bool = False,
    label: str | None = None,
) -> EvalRecord:
    """Score ``kind`` on ``seeds``. Refuses a training seed before any file is written.

    ``allow_transfer`` lets a shared or neighbor checkpoint trained on another
    grid layout remount onto ``scenario``. Independent policies refuse transfer.
    """

    require_eval_seeds(seeds)
    learned = (
        ControllerName.PPO,
        ControllerName.PPO_SCRATCH,
        ControllerName.PPO_INDEPENDENT,
        ControllerName.PPO_SHARED,
        ControllerName.PPO_NEIGHBORS,
    )
    if kind in learned:
        grid = kind in (
            ControllerName.PPO_INDEPENDENT,
            ControllerName.PPO_SHARED,
            ControllerName.PPO_NEIGHBORS,
        )
        if grid and not scenario.layout.is_grid:
            raise ValueError(f"{kind.value} is evaluated on a grid layout")
        if not grid and scenario.layout is not NetworkLayout.SINGLE:
            raise ValueError("PPO is evaluated on the single-intersection environment")
        if not checkpoints:
            raise ValueError(f"{kind.value} evaluation needs at least one checkpoint")
        return _evaluate_learned(
            kind,
            scenario,
            seeds,
            work_dir,
            checkpoints,
            deterministic=deterministic,
            allow_transfer=allow_transfer,
            label=label,
        )
    if kind not in (*BASELINE_CONTROLLERS, ControllerName.FIXED_SWITCHING):
        raise ValueError(f"{kind.value} is not a baseline")
    scores = tuple(
        score_episode(kind, scenario, seed, work_dir / str(seed.value)) for seed in seeds
    )
    config = _identity(kind, scenario, seeds, _baseline_settings(kind, scenario))
    return _baseline_record(kind, scenario, seeds, scores, config)


def require_eval_seeds(seeds: tuple[EvalSeed, ...]) -> None:
    if len(seeds) == 0:
        raise ValueError("evaluation needs at least one EvalSeed")
    for seed in seeds:
        if type(seed) is not EvalSeed:
            raise TypeError("evaluation takes an EvalSeed")


def train_seed_mean_delay(
    checkpoint: Path,
    scenario: Scenario,
    seeds: tuple[Any, ...],
    work_dir: Path,
    *,
    decision_interval_s: int,
) -> float:
    """Mean ``timeLoss`` on train seeds. Used to compare settings before any held-out run.

    This is not the harness. It rejects an ``EvalSeed`` so a tuning loop cannot
    score the test split by calling the diagnosis helper.
    """

    from signalflow.domain import TrainSeed

    if len(seeds) == 0:
        raise ValueError("train-seed scoring needs at least one TrainSeed")
    for seed in seeds:
        if type(seed) is not TrainSeed:
            raise TypeError("train-seed scoring takes a TrainSeed")
    model = load_policy(checkpoint)
    losses: list[float] = []
    for seed in seeds:
        trips = run_policy_episode(
            model,
            scenario,
            seed,
            work_dir / str(seed.value),
            decision_interval_s=decision_interval_s,
            deterministic=True,
        )
        metrics = summarize(trips)
        if not metrics.complete or metrics.mean_time_loss_s is None:
            raise RuntimeError(
                f"train seed {seed.value} did not finish: "
                f"unfinished={metrics.unfinished} teleports={metrics.teleports} "
                f"removed={metrics.removed}"
            )
        losses.append(metrics.mean_time_loss_s)
    return sum(losses) / len(losses)


def _evaluate_learned(
    kind: ControllerName,
    scenario: Scenario,
    seeds: tuple[EvalSeed, ...],
    work_dir: Path,
    checkpoints: tuple[Path, ...],
    *,
    deterministic: bool,
    allow_transfer: bool = False,
    label: str | None = None,
) -> EvalRecord:
    from signalflow.scenarios import junction_ids, scenario_by_name

    runs: list[TrainingRun] = []
    settings: list[dict[str, Any]] = []
    transfer_from: str | None = None
    for checkpoint in checkpoints:
        sidecar = _read_sidecar(checkpoint)
        trained_name = str(sidecar["scenario"])
        transferring = trained_name != scenario.name
        if transferring:
            if not allow_transfer:
                raise ValueError(f"{checkpoint} was trained on {trained_name}, not {scenario.name}")
            if kind not in (ControllerName.PPO_SHARED, ControllerName.PPO_NEIGHBORS):
                raise ValueError("zero-shot transfer needs a shared or neighbor policy")
            trained = scenario_by_name(trained_name)
            if not trained.layout.is_grid or not scenario.layout.is_grid:
                raise ValueError("zero-shot transfer is between grid layouts")
            if transfer_from is None:
                transfer_from = trained.layout.value
            elif transfer_from != trained.layout.value:
                raise ValueError("all transfer checkpoints must share one source layout")
        interval = int(sidecar["decision_interval_s"])
        obs_dim = sidecar.get("observation_dim")
        expected_dim = grid_obs_dim(
            kind is ControllerName.PPO_NEIGHBORS,
            bool(sidecar.get("options", {}).get("neighbor_phase", False)),
            bool(sidecar.get("options", {}).get("lane_cells", False)),
            bool(sidecar.get("options", {}).get("neighbor_cells", False)),
            bool(sidecar.get("options", {}).get("lane_speeds", False)),
        )
        if obs_dim != expected_dim:
            raise ValueError(
                f"{checkpoint} observation_dim is {obs_dim}, expected {expected_dim}. "
                "Retrain the checkpoint. The Milestone 3 zips do not see green elapsed time."
            )
        if kind is ControllerName.PPO_SCRATCH:
            from signalflow.ppo_scratch import ALGORITHM, ScratchPolicy

            if sidecar.get("algorithm") != ALGORITHM:
                raise ValueError(f"{checkpoint} is not a {ALGORITHM} checkpoint")
            model = ScratchPolicy.load(checkpoint)
        elif kind in (
            ControllerName.PPO_INDEPENDENT,
            ControllerName.PPO_SHARED,
            ControllerName.PPO_NEIGHBORS,
        ):
            from signalflow.ppo_grid import GridPolicy

            model = GridPolicy.load(checkpoint)
            if sidecar.get("algorithm") != kind.value:
                raise ValueError(f"{checkpoint} is {sidecar.get('algorithm')}, not {kind.value}")
            if model.neighbors != (kind is ControllerName.PPO_NEIGHBORS):
                raise ValueError(f"{checkpoint} neighbor flag does not match {kind.value}")
            if model.obs_dim != obs_dim:
                raise ValueError(
                    f"{checkpoint} network observes {model.obs_dim}, sidecar says {obs_dim}"
                )
            if transferring:
                model = model.remount(junction_ids(scenario.layout))
        else:
            model = load_policy(checkpoint)
        scores: list[SeedScore] = []
        for seed in seeds:
            episode_dir = work_dir / f"seed-{sidecar['algorithm_seed']}" / str(seed.value)
            if kind in (
                ControllerName.PPO_INDEPENDENT,
                ControllerName.PPO_SHARED,
                ControllerName.PPO_NEIGHBORS,
            ):
                from signalflow.ppo_grid import run_grid_episode

                trips = run_grid_episode(
                    model,
                    scenario,
                    seed,
                    episode_dir,
                    decision_interval_s=interval,
                )
            else:
                trips = run_policy_episode(
                    model,
                    scenario,
                    seed,
                    episode_dir,
                    decision_interval_s=interval,
                    deterministic=deterministic,
                )
            scores.append(_score(kind, scenario, seed, trips))
        digest = sha256_file(checkpoint)
        runs.append(
            TrainingRun(
                algorithm_seed=int(sidecar["algorithm_seed"]),
                checkpoint_sha256=digest,
                per_seed=tuple(_entry(score) for score in scores),
                summary=_block(tuple(scores), _OVER_DEMAND),
            )
        )
        row = {
            "algorithm_seed": int(sidecar["algorithm_seed"]),
            "checkpoint_sha256": digest,
            "decision_interval_s": interval,
            "deterministic_eval": deterministic,
            "hyperparameters": sidecar["hyperparameters"],
            "observation_dim": int(obs_dim) if obs_dim is not None else OBS_DIM,
            "total_timesteps": int(sidecar["total_timesteps"]),
            "demand_pool": list(sidecar["demand_pool"]),
            "trained_scenario": trained_name,
        }
        if "options" in sidecar:
            row["options"] = sidecar["options"]
        if transferring:
            row["transfer"] = True
            row["source_layout"] = transfer_from
        settings.append(row)
    controller_label = label or kind.value
    if transfer_from is not None:
        controller_label = f"{controller_label}_zeroshot_{transfer_from}"
    identity_settings: dict[str, Any] = {
        "checkpoints": settings,
        "deterministic_eval": deterministic,
    }
    if transfer_from is not None:
        identity_settings["transfer_from"] = transfer_from
    config = _identity(kind, scenario, seeds, identity_settings)
    return EvalRecord(
        schema=SCHEMA,
        controller=controller_label,
        scenario=scenario.name,
        seeds=tuple(seed.value for seed in seeds),
        git_commit=git_commit(),
        config_hash=experiment_hash(config),
        config=config,
        per_seed=(),
        runs=tuple(runs),
        summary=_block_across_runs(runs),
    )


def _baseline_record(
    kind: ControllerName,
    scenario: Scenario,
    seeds: tuple[EvalSeed, ...],
    scores: tuple[SeedScore, ...],
    config: dict[str, Any],
) -> EvalRecord:
    return EvalRecord(
        schema=SCHEMA,
        controller=kind.value,
        scenario=scenario.name,
        seeds=tuple(seed.value for seed in seeds),
        git_commit=git_commit(),
        config_hash=experiment_hash(config),
        config=config,
        per_seed=tuple(_entry(score) for score in scores),
        runs=(),
        summary=_block(scores, _OVER_DEMAND),
    )


def _identity(
    kind: ControllerName,
    scenario: Scenario,
    seeds: tuple[EvalSeed, ...],
    settings: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "controller": kind.value,
        "scenario": {
            "demand": scenario.demand.value,
            "horizon_s": scenario.horizon_s,
            "insert_end_s": scenario.insert_end_s,
            "layout": scenario.layout.value,
            "rates": rate_rows(scenario),
            # Named only when it is not the first version's, whose recorded hashes stay valid.
            **(
                {"min_green_s": scenario.min_green_s} if scenario.min_green_s != MIN_GREEN_S else {}
            ),
            **({"imperfect_drivers": True} if scenario.imperfect_drivers else {}),
        },
        "seeds": [seed.value for seed in seeds],
        "settings": settings,
        "sumo": sumo_version(),
    }


def _baseline_settings(kind: ControllerName, scenario: Scenario) -> dict[str, Any]:
    if kind is ControllerName.FIXED_TIME:
        return {"program": "static", "green_s": GREEN_S, "yellow_s": YELLOW_S, "offset_s": 0}
    if kind is ControllerName.FIXED_TUNED:
        return {**asdict(tuned_plan(scenario)), "yellow_s": YELLOW_S}
    if kind is ControllerName.FIXED_SWITCHING:
        plans = switching_plans(scenario)
        rows = [{"start_s": start_s, **asdict(plan)} for start_s, plan in plans]
        return {"plans": rows, "yellow_s": YELLOW_S}
    if kind is ControllerName.MAX_PRESSURE:
        return {
            "rule": "through_halting_difference",
            "tie": "keep_current",
            "min_green_s": scenario.min_green_s,
            "max_green_s": MAX_GREEN_S,
            "yellow_s": YELLOW_S,
        }
    if kind is ControllerName.RANDOM:
        return {
            "draw": "one_bernoulli_per_second",
            "min_green_s": scenario.min_green_s,
            "max_green_s": MAX_GREEN_S,
            "yellow_s": YELLOW_S,
        }
    raise AssertionError(kind)


def _read_sidecar(checkpoint: Path) -> dict[str, Any]:
    path = checkpoint.with_suffix(".json")
    if not path.is_file():
        raise FileNotFoundError(f"missing training sidecar {path}")
    import json

    payload = json.loads(path.read_text())
    for key in (
        "scenario",
        "algorithm_seed",
        "decision_interval_s",
        "hyperparameters",
        "total_timesteps",
        "demand_pool",
    ):
        if key not in payload:
            raise ValueError(f"{path} is missing {key}")
    return payload


def _score(
    kind: ControllerName,
    scenario: Scenario,
    seed: EvalSeed,
    trips: tuple,
) -> SeedScore:
    metrics = summarize(trips)
    mean = p95 = None
    if (
        metrics.complete
        and metrics.mean_time_loss_s is not None
        and metrics.p95_time_loss_s is not None
    ):
        mean = metrics.mean_time_loss_s
        p95 = metrics.p95_time_loss_s
    return SeedScore(
        controller=kind,
        scenario=scenario,
        seed=seed,
        mean_time_loss_s=mean,
        p95_time_loss_s=p95,
        throughput=metrics.throughput,
        unfinished=metrics.unfinished,
        teleports=metrics.teleports,
        removed=metrics.removed,
    )


def _entry(score: SeedScore) -> SeedEntry:
    return SeedEntry(
        seed=score.seed.value,
        mean_time_loss_s=score.mean_time_loss_s,
        p95_time_loss_s=score.p95_time_loss_s,
        throughput=score.throughput,
        unfinished=score.unfinished,
        teleports=score.teleports,
        removed=score.removed,
    )


def _block(scores: tuple[SeedScore, ...], over: str) -> SpreadBlock:
    row = aggregate(scores)
    return SpreadBlock(
        n=row.n_seeds,
        over=over,
        mean_time_loss_s=row.mean_time_loss_s,
        std_time_loss_s=row.std_time_loss_s,
        ci95_low_s=row.ci95_low_s,
        ci95_high_s=row.ci95_high_s,
        mean_p95_time_loss_s=row.mean_p95_time_loss_s,
        std_p95_time_loss_s=row.std_p95_time_loss_s,
        mean_throughput=row.mean_throughput,
        std_throughput=row.std_throughput,
    )


def _block_across_runs(runs: list[TrainingRun]) -> SpreadBlock:
    incomplete = any(
        run.summary.mean_time_loss_s is None or run.summary.mean_p95_time_loss_s is None
        for run in runs
    )
    if incomplete:
        throughput = spread([run.summary.mean_throughput for run in runs])
        return SpreadBlock(
            n=len(runs),
            over=_OVER_TRAINING,
            mean_time_loss_s=None,
            std_time_loss_s=None,
            ci95_low_s=None,
            ci95_high_s=None,
            mean_p95_time_loss_s=None,
            std_p95_time_loss_s=None,
            mean_throughput=throughput[0],
            std_throughput=throughput[1],
        )
    delay = spread([float(run.summary.mean_time_loss_s) for run in runs])
    p95 = spread([float(run.summary.mean_p95_time_loss_s) for run in runs])
    throughput = spread([run.summary.mean_throughput for run in runs])
    return SpreadBlock(
        n=len(runs),
        over=_OVER_TRAINING,
        mean_time_loss_s=delay[0],
        std_time_loss_s=delay[1],
        ci95_low_s=delay[2],
        ci95_high_s=delay[3],
        mean_p95_time_loss_s=p95[0],
        std_p95_time_loss_s=p95[1],
        mean_throughput=throughput[0],
        std_throughput=throughput[1],
    )


def save_evaluation(record: EvalRecord, directory: Path) -> Path:
    path = directory / record.scenario / f"{record.controller}.json"
    write_record(record, path)
    return path
