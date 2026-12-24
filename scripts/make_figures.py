#!/usr/bin/env python3
"""Draw the writeup figures from committed result files.

Numbers come from the markdown tables and the curve sidecars. A missing grid
table skips that figure and says so. It does not fill in a value.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = ROOT / "results" / "heldout.md"
GRID_NORM = ROOT / "results" / "heldout_grid_timeloss_norm.md"
GRID_3X3 = ROOT / "results" / "heldout_grid_3x3.md"
CURVE_DIR = ROOT / "checkpoints" / "ppo_scratch" / "single-rush_ew"
OUT = ROOT / "docs" / "figures"

_SINGLE = (
    ("fixed_time", "fixed"),
    ("fixed_tuned", "tuned"),
    ("max_pressure", "max-pressure"),
    ("random", "random"),
    ("ppo", "SB3"),
    ("ppo_scratch", "scratch"),
)
_GRID = (
    ("fixed_time", "fixed"),
    ("fixed_tuned", "tuned"),
    ("max_pressure", "max-pressure"),
    ("random", "random"),
    ("ppo_independent", "independent"),
    ("ppo_shared", "shared"),
    ("ppo_neighbors", "neighbors"),
)
_TRANSFER = (
    ("ppo_shared_zeroshot_grid_2x2", "shared, from 2x2"),
    ("ppo_neighbors_zeroshot_grid_2x2", "neighbors, from 2x2"),
)


def summary_rows(text: str) -> list[dict[str, str]]:
    """The first markdown table. Later tables in the same file are per-seed."""

    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if all(set(cell) <= set("-: ") for cell in cells):
            continue
        if len(cells) != len(header):
            raise ValueError(f"table row has {len(cells)} cells, header has {len(header)}")
        rows.append(dict(zip(header, cells, strict=True)))
    if not rows or header is None:
        raise ValueError("no summary table")
    return rows


def _cell(row: dict[str, str], column: str) -> float:
    try:
        return float(row[column])
    except KeyError as exc:
        raise ValueError(f"table has no column {column!r}") from exc
    except ValueError as exc:
        raise ValueError(f"{column} is not a number: {row[column]!r}") from exc


def _pick(
    rows: list[dict[str, str]], scenario: str, order: tuple[tuple[str, str], ...]
) -> list[tuple[str, float, float, float, float]]:
    by_name = {row["Controller"]: row for row in rows if row["Scenario"] == scenario}
    picked = []
    for key, label in order:
        if key not in by_name:
            raise ValueError(f"{scenario} has no {key} row")
        row = by_name[key]
        picked.append(
            (
                label,
                _cell(row, "Mean delay (s)"),
                _cell(row, "std"),
                _cell(row, "Mean p95 (s)"),
                _cell(row, "std p95"),
            )
        )
    return picked


def _bars(axis, labels: list[str], means: list[float], stds: list[float], title: str) -> None:
    positions = list(range(len(labels)))
    axis.bar(positions, means, yerr=stds, capsize=3, color="#3d5a80")
    axis.set_xticks(positions, labels, rotation=30, ha="right")
    axis.set_ylabel("Time loss (s)")
    axis.set_title(title)


def write_single_rush(rows: list[dict[str, str]], dest: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picked = _pick(rows, "single-rush_ew", _SINGLE)
    labels = [item[0] for item in picked]
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    _bars(
        axes[0],
        labels,
        [item[1] for item in picked],
        [item[2] for item in picked],
        "Mean",
    )
    _bars(
        axes[1],
        labels,
        [item[3] for item in picked],
        [item[4] for item in picked],
        "95th percentile",
    )
    figure.suptitle("Single intersection, east-west rush")
    figure.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(dest, dpi=120)
    plt.close(figure)


def write_grid(rows: list[dict[str, str]], dest: Path, size: str = "2x2") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = _GRID if size == "2x2" else (*_GRID, *_TRANSFER)
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for axis, scenario, title in (
        (axes[0], f"grid_{size}-balanced", "Balanced"),
        (axes[1], f"grid_{size}-rush_ew", "East-west rush"),
    ):
        picked = _pick(rows, scenario, order)
        _bars(
            axis,
            [item[0] for item in picked],
            [item[1] for item in picked],
            [item[2] for item in picked],
            title,
        )
    figure.suptitle(f"{size} grid, mean time loss")
    figure.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(dest, dpi=120)
    plt.close(figure)


def write_curve(dest: Path) -> None:
    from signalflow.curves import plot_scenario

    paths = sorted(CURVE_DIR.glob("seed-*.curve.json"))
    if not paths:
        print(f"MISSING {CURVE_DIR}/seed-*.curve.json. Skipped {dest.name}.", file=sys.stderr)
        return
    plot_scenario(paths, dest, "Scratch PPO, single intersection, east-west rush")


def grid_or_skip(table: Path, dest: Path, size: str = "2x2") -> bool:
    if not table.is_file():
        print(
            f"MISSING {table}. Skipped {dest}. No grid numbers were invented.",
            file=sys.stderr,
        )
        return False
    write_grid(summary_rows(table.read_text()), dest, size)
    return True


def main() -> None:
    if not HELD_OUT.is_file():
        raise SystemExit(f"MISSING {HELD_OUT}. Refusing to draw the single-intersection figure.")
    write_single_rush(summary_rows(HELD_OUT.read_text()), OUT / "single-rush.png")
    print(f"wrote {OUT / 'single-rush.png'}")
    if grid_or_skip(GRID_NORM, OUT / "grid.png"):
        print(f"wrote {OUT / 'grid.png'}")
    if grid_or_skip(GRID_3X3, OUT / "grid-3x3.png", "3x3"):
        print(f"wrote {OUT / 'grid-3x3.png'}")
    write_curve(OUT / "scratch-rush-curve.png")
    print(f"wrote {OUT / 'scratch-rush-curve.png'}")


if __name__ == "__main__":
    main()
