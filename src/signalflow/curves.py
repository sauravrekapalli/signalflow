"""Learning curves from the JSON written during training.

The plot reads those files and does not recompute a reward. Re-running this
module on the same JSON writes the same figure, up to matplotlib's text layout.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_curve(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if "episodes" not in payload or "algorithm_seed" not in payload:
        raise ValueError(f"{path} is not a learning curve")
    return payload


def plot_scenario(
    paths: tuple[Path, ...] | list[Path],
    out_path: Path,
    title: str,
    ylabel: str = "Mean lane waiting time (s)",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = [read_curve(path) for path in paths]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for curve in curves:
        episodes = curve["episodes"]
        if not episodes:
            continue
        timesteps = [int(row["timesteps"]) for row in episodes]
        # The return telescopes to about zero. Plot the mean waiting level.
        if "waiting_mean" in episodes[0]:
            series = [float(row["waiting_mean"]) for row in episodes]
        else:
            series = [float(row["reward"]) for row in episodes]
        smoothed = _rolling(series, window=min(10, len(series)))
        axis.plot(
            timesteps,
            smoothed,
            label=f"seed {int(curve['algorithm_seed'])}",
            linewidth=1.6,
        )
    axis.set_title(title)
    axis.set_xlabel("Environment steps")
    axis.set_ylabel(ylabel)
    axis.axhline(0.0, color="0.6", linewidth=0.8)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=120)
    plt.close(figure)


def plot_arms(
    arms: tuple[tuple[str, Path], ...] | list[tuple[str, Path]],
    figure_dir: Path,
) -> tuple[Path, ...]:
    """One figure per scenario, with every arm's seeds on the same axes."""

    names: set[str] = set()
    for _label, root in arms:
        if root.is_dir():
            names.update(path.name for path in root.iterdir() if path.is_dir())
    written: list[Path] = []
    for name in sorted(names):
        groups: list[tuple[str, Path]] = []
        for label, root in arms:
            directory = root / name
            if not directory.is_dir():
                continue
            for curve in sorted(directory.glob("seed-*.curve.json")):
                groups.append((label, curve))
        if not groups:
            continue
        dest = figure_dir / f"learning-{name}.png"
        _plot_labeled(groups, dest, name)
        written.append(dest)
    return tuple(written)


def plot_overlay(sb3_root: Path, scratch_root: Path, figure_dir: Path) -> tuple[Path, ...]:
    """One figure per scenario, with Stable-Baselines3 and the scratch agent on the same axes."""

    names = set()
    if sb3_root.is_dir():
        names.update(path.name for path in sb3_root.iterdir() if path.is_dir())
    if scratch_root.is_dir():
        names.update(path.name for path in scratch_root.iterdir() if path.is_dir())
    written: list[Path] = []
    for name in sorted(names):
        groups: list[tuple[str, Path]] = []
        for label, root in (("sb3", sb3_root), ("scratch", scratch_root)):
            directory = root / name
            if not directory.is_dir():
                continue
            for curve in sorted(directory.glob("seed-*.curve.json")):
                groups.append((label, curve))
        if not groups:
            continue
        dest = figure_dir / f"learning-{name}.png"
        _plot_labeled(groups, dest, name)
        written.append(dest)
    return tuple(written)


def plot_checkpoint_dir(checkpoint_root: Path, figure_dir: Path) -> tuple[Path, ...]:
    """One PNG per scenario directory that contains ``seed-*.curve.json``."""

    written: list[Path] = []
    if not checkpoint_root.is_dir():
        return ()
    for scenario_dir in sorted(path for path in checkpoint_root.iterdir() if path.is_dir()):
        curves = sorted(scenario_dir.glob("seed-*.curve.json"))
        if not curves:
            continue
        dest = figure_dir / f"learning-{scenario_dir.name}.png"
        plot_scenario(curves, dest, scenario_dir.name)
        written.append(dest)
    return tuple(written)


def _plot_labeled(groups: list[tuple[str, Path]], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for label, path in groups:
        curve = read_curve(path)
        episodes = curve["episodes"]
        if not episodes:
            continue
        timesteps = [int(row["timesteps"]) for row in episodes]
        if "waiting_mean" in episodes[0]:
            series = [float(row["waiting_mean"]) for row in episodes]
        else:
            series = [float(row["reward"]) for row in episodes]
        smoothed = _rolling(series, window=min(10, len(series)))
        axis.plot(
            timesteps,
            smoothed,
            label=f"{label} seed {int(curve['algorithm_seed'])}",
            linewidth=1.6,
        )
    axis.set_title(title)
    axis.set_xlabel("Environment steps")
    axis.set_ylabel("Mean lane waiting time (s)")
    axis.axhline(0.0, color="0.6", linewidth=0.8)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False)
    figure.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=120)
    plt.close(figure)


def _rolling(values: list[float], window: int) -> list[float]:
    if window < 1:
        raise ValueError("window must be positive")
    smoothed: list[float] = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        smoothed.append(sum(chunk) / len(chunk))
    return smoothed
