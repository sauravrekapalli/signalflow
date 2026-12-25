"""Command line entry points for inspection, baselines, training, and evaluation."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from signalflow.curves import plot_arms, plot_checkpoint_dir, plot_overlay
from signalflow.domain import (
    ControllerName,
    DemandName,
    EvalSeed,
    IncompleteEpisode,
    NetworkLayout,
    TrainSeed,
)
from signalflow.evaluate import HELDOUT_SEEDS, iter_baseline_rows
from signalflow.harness import evaluate_controller, save_evaluation
from signalflow.metrics import summarize
from signalflow.ppo_config import (
    BATCH_SIZE,
    DECISION_INTERVAL_S,
    N_ENVS,
    N_STEPS,
    TOTAL_TIMESTEPS,
    discount_for_interval,
)
from signalflow.records import load_records, render_table, render_training_seeds
from signalflow.runner import evaluate_fixed_time, inspect_network, run_episode
from signalflow.scenarios import official_scenarios, scenario, scenario_by_name
from signalflow.train import default_algorithm_seeds, train_scenario

_DEMO_HORIZON_S = 250
_DEMO_INSERT_END_S = 80


def inspect(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a headless SUMO episode and print signals, lanes, and a determinism check."
    )
    parser.add_argument("--seed", type=int, default=900_000_000)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    seed = _eval_seed(parser, args.seed)
    work_root = args.work_dir
    if work_root is None:
        with tempfile.TemporaryDirectory() as directory:
            _inspect(seed, Path(directory))
        return
    work_root.mkdir(parents=True, exist_ok=True)
    _inspect(seed, work_root)


def fixed_time(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the static signal program on every official scenario and print delay."
    )
    parser.add_argument("--seed", type=int, default=900_000_000)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    seed = _eval_seed(parser, args.seed)
    if args.work_dir is None:
        with tempfile.TemporaryDirectory() as directory:
            _fixed_time(seed, Path(directory))
        return
    args.work_dir.mkdir(parents=True, exist_ok=True)
    _fixed_time(seed, args.work_dir)


def baselines(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score fixed-time, tuned fixed-time, max-pressure, and random on the held-out seeds."
        )
    )
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    seeds = ", ".join(str(seed.value) for seed in HELDOUT_SEEDS)
    print(f"seeds: {seeds}")
    print(
        "scenario controller complete mean_delay std_delay ci95_low ci95_high "
        "mean_p95 std_p95 mean_throughput std_throughput unfinished teleports removed"
    )
    if args.work_dir is None:
        with tempfile.TemporaryDirectory() as directory:
            _baselines(Path(directory))
        return
    args.work_dir.mkdir(parents=True, exist_ok=True)
    _baselines(args.work_dir)


def evaluate(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a controller on the held-out seeds and write a JSON record. "
            "The table is rendered from those records."
        )
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--controller", choices=[kind.value for kind in ControllerName])
    parser.add_argument(
        "--baselines",
        action="store_true",
        help="Score fixed_time, fixed_tuned, max_pressure, and random.",
    )
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument(
        "--allow-transfer",
        action="store_true",
        help=(
            "Allow a shared or neighbor checkpoint trained on another grid "
            "to remount onto this scenario (zero-shot transfer)."
        ),
    )
    parser.add_argument("--label", help="Controller name in the record, for a trainer variant.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/records"))
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args(argv)
    spec = _scenario(parser, args.scenario)
    if args.baselines == (args.controller is not None):
        parser.error("pass either --baselines or --controller")
    if args.label and args.baselines:
        parser.error("--label applies to learned controllers only")
    if args.allow_transfer and args.baselines:
        parser.error("--allow-transfer applies to learned controllers only")
    kinds = (
        (
            ControllerName.FIXED_TIME,
            ControllerName.FIXED_TUNED,
            ControllerName.MAX_PRESSURE,
            ControllerName.RANDOM,
            *((ControllerName.FIXED_SWITCHING,) if spec.demand is DemandName.SHIFTING else ()),
        )
        if args.baselines
        else (ControllerName(args.controller),)
    )
    checkpoints = tuple(args.checkpoint)
    learned = {
        ControllerName.PPO,
        ControllerName.PPO_SCRATCH,
        ControllerName.PPO_INDEPENDENT,
        ControllerName.PPO_SHARED,
        ControllerName.PPO_NEIGHBORS,
    }
    if any(kind in learned for kind in kinds) and not checkpoints:
        kind = next(kind for kind in kinds if kind in learned)
        if args.allow_transfer:
            parser.error("--allow-transfer needs explicit --checkpoint paths")
        default_dir = _checkpoint_dir(kind, spec.name)
        pattern = "seed-*.zip" if kind is ControllerName.PPO else "seed-*.pt"
        checkpoints = tuple(sorted(default_dir.glob(pattern)))
        if not checkpoints:
            parser.error(f"no checkpoints in {default_dir}")

    def _run(work_root: Path) -> None:
        for kind in kinds:
            record = evaluate_controller(
                kind,
                spec,
                HELDOUT_SEEDS,
                work_root / spec.name / kind.value,
                checkpoints=checkpoints if kind in learned else (),
                allow_transfer=args.allow_transfer,
                label=args.label,
            )
            path = save_evaluation(record, args.out_dir)
            print(
                f"wrote {path} {record.config_hash} "
                f"mean={_fmt(record.summary.mean_time_loss_s)} "
                f"over={record.summary.n} {record.summary.over}"
            )

    if args.work_dir is None:
        with tempfile.TemporaryDirectory() as directory:
            _run(Path(directory))
        return
    args.work_dir.mkdir(parents=True, exist_ok=True)
    _run(args.work_dir)


def train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train PPO on one scenario. Grid arms need a grid layout."
    )
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--algorithm",
        choices=("sb3", "scratch", "independent", "shared", "neighbors"),
        default="sb3",
    )
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--n-envs", type=int, default=N_ENVS)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--reward", choices=("delta", "level", "time_loss"), default="delta")
    parser.add_argument("--decision-interval", type=int, default=DECISION_INTERVAL_S)
    parser.add_argument("--neighbor-phase", action="store_true")
    parser.add_argument("--skip-forced", action="store_true")
    parser.add_argument("--neighbor-reward", type=float, default=0.0)
    parser.add_argument("--grid-critic", action="store_true")
    parser.add_argument("--lane-cells", action="store_true")
    parser.add_argument("--neighbor-cells", action="store_true")
    parser.add_argument("--lane-speeds", action="store_true")
    parser.add_argument("--approach-net", action="store_true")
    parser.add_argument("--gamma", type=float, help="Default: 0.99 per 5 s, rescaled.")
    parser.add_argument("--gae-lambda", type=float, help="Default: 0.95 per 5 s, rescaled.")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    spec = _scenario(parser, args.scenario)
    grid_algorithm = args.algorithm in ("independent", "shared", "neighbors")
    if grid_algorithm and not spec.layout.is_grid:
        parser.error("independent, shared, and neighbors train on a grid layout")
    if not grid_algorithm and spec.layout is not NetworkLayout.SINGLE:
        parser.error("PPO trains on a single-intersection scenario")
    if not grid_algorithm and (
        args.neighbor_phase
        or args.skip_forced
        or args.neighbor_reward
        or args.grid_critic
        or args.lane_cells
        or args.neighbor_cells
        or args.lane_speeds
        or args.approach_net
        or args.gamma is not None
        or args.gae_lambda is not None
        or args.decision_interval != DECISION_INTERVAL_S
    ):
        parser.error("the trainer variants apply to the grid arms only")
    if args.neighbor_phase and args.algorithm != "neighbors":
        parser.error("--neighbor-phase needs --algorithm neighbors")
    if args.lane_cells and not args.neighbor_phase:
        parser.error("--lane-cells needs --neighbor-phase")
    if args.neighbor_cells and not args.lane_cells:
        parser.error("--neighbor-cells needs --lane-cells")
    if args.lane_speeds and not args.neighbor_cells:
        parser.error("--lane-speeds needs --neighbor-cells")
    if args.approach_net and (not args.lane_cells or args.grid_critic):
        parser.error("--approach-net needs --lane-cells and has no grid critic")
    if grid_algorithm and args.reward != "time_loss":
        parser.error("the grid arms use the time-loss reward")
    try:
        if args.seeds:
            algorithm_seeds = tuple(TrainSeed(value) for value in args.seeds)
        elif grid_algorithm:
            from signalflow.ppo_grid import grid_algorithm_seeds

            algorithm_seeds = grid_algorithm_seeds()
        else:
            algorithm_seeds = default_algorithm_seeds()
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    timesteps = args.timesteps
    if timesteps is None:
        from signalflow.ppo_grid import GRID_TOTAL_TIMESTEPS

        timesteps = GRID_TOTAL_TIMESTEPS if grid_algorithm else TOTAL_TIMESTEPS
    if args.algorithm == "scratch":
        from signalflow.ppo_scratch import train_scratch

        default_root = Path("checkpoints/ppo_scratch")
        trainer = train_scratch
        written = trainer(
            spec,
            args.out_dir if args.out_dir is not None else default_root / spec.name,
            algorithm_seeds=algorithm_seeds,
            total_timesteps=timesteps,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            reward=args.reward,
        )
    elif grid_algorithm:
        from signalflow.ppo_grid import GridOptions, train_grid

        gamma, gae_lambda = discount_for_interval(args.decision_interval)
        options = GridOptions(
            neighbor_phase=args.neighbor_phase,
            skip_forced=args.skip_forced,
            neighbor_reward=args.neighbor_reward,
            grid_critic=args.grid_critic,
            lane_cells=args.lane_cells,
            neighbor_cells=args.neighbor_cells,
            lane_speeds=args.lane_speeds,
            approach_net=args.approach_net,
        )
        kind = {
            "independent": ControllerName.PPO_INDEPENDENT,
            "shared": ControllerName.PPO_SHARED,
            "neighbors": ControllerName.PPO_NEIGHBORS,
        }[args.algorithm]
        default_root = _checkpoint_dir(kind, spec.name)
        written = train_grid(
            spec,
            args.out_dir if args.out_dir is not None else default_root,
            kind,
            algorithm_seeds=algorithm_seeds,
            total_timesteps=timesteps,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            gamma=gamma if args.gamma is None else args.gamma,
            gae_lambda=gae_lambda if args.gae_lambda is None else args.gae_lambda,
            decision_interval_s=args.decision_interval,
            options=options,
        )
    else:
        default_root = Path("checkpoints/ppo")
        written = train_scenario(
            spec,
            args.out_dir if args.out_dir is not None else default_root / spec.name,
            algorithm_seeds=algorithm_seeds,
            total_timesteps=timesteps,
            n_envs=args.n_envs,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            reward=args.reward,
        )
    for path in written:
        print(path)


def report(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render the held-out table from result records and write learning-curve figures."
        )
    )
    parser.add_argument("--records", type=Path, default=Path("results/records"))
    parser.add_argument("--scenario-prefix", default=None)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/ppo"))
    parser.add_argument("--scratch-checkpoints", type=Path, default=Path("checkpoints/ppo_scratch"))
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="label=checkpoint directory, repeated. Draws those arms on one figure per scenario.",
    )
    parser.add_argument("--figures", type=Path, default=Path("results/figures"))
    parser.add_argument("--write-figures", action="store_true")
    args = parser.parse_args(argv)
    records = load_records(args.records)
    if args.scenario_prefix:
        records = tuple(
            record for record in records if record.scenario.startswith(args.scenario_prefix)
        )
    print(render_table(records))
    training = render_training_seeds(records)
    if training:
        print()
        print(training)
    if args.write_figures:
        if args.arm:
            arms = tuple(_arm(parser, item) for item in args.arm)
            for path in plot_arms(arms, args.figures):
                print(f"wrote {path}")
        elif args.scratch_checkpoints.is_dir():
            for path in plot_overlay(args.checkpoints, args.scratch_checkpoints, args.figures):
                print(f"wrote {path}")
        else:
            for path in plot_checkpoint_dir(args.checkpoints, args.figures):
                print(f"wrote {path}")


def _baselines(work_root: Path) -> None:
    for row in iter_baseline_rows(official_scenarios(), HELDOUT_SEEDS, work_root):
        print(
            f"{row.scenario_name}"
            f" {row.controller.value}"
            f" {row.n_complete}/{row.n_seeds}"
            f" {_fmt(row.mean_time_loss_s)}"
            f" {_fmt(row.std_time_loss_s)}"
            f" {_fmt(row.ci95_low_s)}"
            f" {_fmt(row.ci95_high_s)}"
            f" {_fmt(row.mean_p95_time_loss_s)}"
            f" {_fmt(row.std_p95_time_loss_s)}"
            f" {_fmt(row.mean_throughput)}"
            f" {_fmt(row.std_throughput)}"
            f" {row.unfinished}"
            f" {row.teleports}"
            f" {row.removed}"
        )


def _inspect(seed: EvalSeed, work_root: Path) -> None:
    for layout in (NetworkLayout.SINGLE, NetworkLayout.GRID_2X2, NetworkLayout.GRID_3X3):
        report = inspect_network(layout, work_root / layout.value / "inspect")
        print(f"layout: {layout.value}")
        print(f"lanes: {report.lane_count}")
        print(f"traffic_lights: {len(report.signals)}")
        for program in report.signals:
            unique_lanes = tuple(dict.fromkeys(program.controlled_lanes))
            print(f"  {program.tls_id}")
            print(f"    links: {program.link_count}")
            print(f"    controlled_lanes: {len(unique_lanes)}")
            for index, phase in enumerate(program.phases):
                print(f"    phase {index}: {phase.duration_s:g}s {phase.state}")
        for observation in report.observations:
            if observation.tls_id != report.signals[0].tls_id:
                continue
            print(f"  state t={observation.time_s:g} {observation.state}")
        demo = scenario(
            layout,
            DemandName.BALANCED,
            horizon_s=_DEMO_HORIZON_S,
            insert_end_s=_DEMO_INSERT_END_S,
        )
        first = run_episode(demo, seed, work_root / layout.value / "run-1")
        second = run_episode(demo, seed, work_root / layout.value / "run-2")
        metrics = summarize(first)
        print(
            "  determinism:"
            f" identical={first == second}"
            f" throughput={metrics.throughput}"
            f" unfinished={metrics.unfinished}"
            f" teleports={metrics.teleports}"
            f" removed={metrics.removed}"
            f" mean_delay_s={_fmt(metrics.mean_time_loss_s)}"
            f" p95_delay_s={_fmt(metrics.p95_time_loss_s)}"
        )


def _fixed_time(seed: EvalSeed, work_root: Path) -> None:
    print("controller: fixed_time")
    print(f"seed: {seed.value}")
    print("scenario throughput mean_delay_s p95_delay_s unfinished teleports removed config_hash")
    for spec in official_scenarios():
        try:
            result = evaluate_fixed_time(spec, seed, work_root / spec.name)
        except IncompleteEpisode as exc:
            print(f"{spec.name} {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        print(
            f"{result.scenario.name}"
            f" {result.throughput}"
            f" {result.mean_time_loss_s:.3f}"
            f" {result.p95_time_loss_s:.3f}"
            f" {result.unfinished}"
            f" {result.teleports}"
            f" {result.removed}"
            f" {result.config_hash}"
        )
        print(f"  git_commit: {result.git_commit}")


def _checkpoint_dir(kind: ControllerName, scenario_name: str) -> Path:
    roots = {
        ControllerName.PPO: "checkpoints/ppo",
        ControllerName.PPO_SCRATCH: "checkpoints/ppo_scratch",
        ControllerName.PPO_INDEPENDENT: "checkpoints/ppo_independent",
        ControllerName.PPO_SHARED: "checkpoints/ppo_shared",
        ControllerName.PPO_NEIGHBORS: "checkpoints/ppo_neighbors",
    }
    return Path(roots[kind]) / scenario_name


def _arm(parser: argparse.ArgumentParser, text: str) -> tuple[str, Path]:
    if "=" not in text:
        parser.error(f"--arm must be label=directory, got {text!r}")
    label, directory = text.split("=", 1)
    if not label or not directory:
        parser.error(f"--arm must be label=directory, got {text!r}")
    return label, Path(directory)


def _scenario(parser: argparse.ArgumentParser, name: str):
    try:
        return scenario_by_name(name)
    except ValueError as exc:
        parser.error(str(exc))


def _eval_seed(parser: argparse.ArgumentParser, value: int) -> EvalSeed:
    try:
        return EvalSeed(value)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))


def _fmt(value: float | None) -> str:
    if value is None:
        return "undefined"
    return f"{value:.3f}"
