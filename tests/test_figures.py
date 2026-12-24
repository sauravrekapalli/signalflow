import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _script():
    path = _ROOT / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_summary_table_is_the_first_one() -> None:
    text = (_ROOT / "results" / "heldout.md").read_text()
    rows = _script().summary_rows(text)
    row = next(
        item
        for item in rows
        if item["Scenario"] == "single-rush_ew" and item["Controller"] == "ppo_scratch"
    )
    line = next(
        item for item in text.splitlines() if item.startswith("| single-rush_ew | ppo_scratch |")
    )
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    assert row["Mean delay (s)"] == cells[2]
    assert row["Mean p95 (s)"] == cells[5]


def test_a_missing_grid_table_writes_nothing(tmp_path: Path, capsys) -> None:
    dest = tmp_path / "grid.png"
    assert _script().grid_or_skip(tmp_path / "absent.md", dest) is False
    assert "No grid numbers were invented." in capsys.readouterr().err
    assert not dest.is_file()


def _grid_table() -> str:
    header = (
        "| Scenario | Controller | Mean delay (s) | std | 95% CI | Mean p95 (s) "
        "| std p95 | Mean throughput | std throughput | Spread across |"
    )
    rule = "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |"
    lines = [header, rule]
    for scenario in ("grid_2x2-balanced", "grid_2x2-rush_ew"):
        for index, controller in enumerate(
            (
                "fixed_time",
                "fixed_tuned",
                "max_pressure",
                "random",
                "ppo_independent",
                "ppo_shared",
                "ppo_neighbors",
            )
        ):
            mean = 10 + index
            lines.append(
                f"| {scenario} | {controller} | {mean:.3f} | 0.100 | 1 to 2 | 20.000 "
                "| 0.200 | 1000.000 | 1.000 | 5 demand seeds |"
            )
    return "\n".join(lines) + "\n"


def test_readme_quotes_the_held_out_means() -> None:
    script = _script()
    readme = (_ROOT / "README.md").read_text()
    single = script.summary_rows((_ROOT / "results" / "heldout.md").read_text())
    scratch = next(
        item
        for item in single
        if item["Scenario"] == "single-rush_ew" and item["Controller"] == "ppo_scratch"
    )
    grid = script.summary_rows((_ROOT / "results" / "heldout_grid_timeloss_norm.md").read_text())
    independent = next(
        item
        for item in grid
        if item["Scenario"] == "grid_2x2-balanced" and item["Controller"] == "ppo_independent"
    )
    assert scratch["Mean delay (s)"] in readme
    assert independent["Mean delay (s)"] in readme
    assert "TODO" not in readme


def test_readme_quotes_the_3x3_table() -> None:
    script = _script()
    readme = (_ROOT / "README.md").read_text()
    section = readme.split("### 3x3 grid", 1)[1].split("## Figures", 1)[0]
    rows = script.summary_rows((_ROOT / "results" / "heldout_grid_3x3.md").read_text())
    for row in rows:
        assert row["Mean delay (s)"] in section
        assert row["Mean p95 (s)"] in section


def test_the_3x3_table_becomes_a_png(tmp_path: Path) -> None:
    dest = tmp_path / "grid-3x3.png"
    table = _ROOT / "results" / "heldout_grid_3x3.md"
    assert _script().grid_or_skip(table, dest, "3x3") is True
    assert dest.stat().st_size > 1000


def test_a_grid_table_becomes_a_png(tmp_path: Path) -> None:
    table = tmp_path / "heldout_grid_timeloss_norm.md"
    table.write_text(_grid_table())
    dest = tmp_path / "grid.png"
    assert _script().grid_or_skip(table, dest) is True
    assert dest.is_file()
    assert dest.stat().st_size > 1000
