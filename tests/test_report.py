"""The Mac script is the full experiment. CI does not run it."""

from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_milestone3_mac.sh"


def test_mac_script_trains_both_scenarios_and_writes_records() -> None:
    text = _SCRIPT.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "brew tap dlr-ts/sumo" in text
    assert "export SUMO_HOME=" in text
    assert "uv sync" in text
    assert "--scenario single-balanced" in text
    assert "--scenario single-rush_ew" in text
    assert "--timesteps 150000" in text
    assert "--reward delta" in text
    assert "--n-envs 4" in text
    assert "signalflow-eval" in text
    assert "--baselines" in text
    assert "--controller ppo" in text
    assert "results/heldout.md" in text
    assert "results/records" in text
    assert _SCRIPT.stat().st_mode & 0o111


def test_time_loss_script_keeps_the_waiting_table() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_m5_reward_mac.sh"
    text = script.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "--reward time_loss" in text
    assert "--timesteps 153600" in text
    assert "--n-envs 5" in text
    assert "results/heldout_grid_timeloss.md" in text
    assert "results/records_timeloss" in text
    assert "results/m5_reward.done" in text
    assert "git add -f" in text
    assert "checkpoints/ppo_neighbors/grid_2x2-rush_ew" in text
    assert "tee results/heldout_grid.md" not in text
    assert script.stat().st_mode & 0o111


def test_norm_script_keeps_both_earlier_tables() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_m5_norm_mac.sh"
    text = script.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "--reward time_loss" in text
    assert "--timesteps 153600" in text
    assert "--n-envs 5" in text
    assert '"reward_norm": "return_std"' in text
    assert "results/heldout_grid_timeloss_norm.md" in text
    assert "results/records_timeloss_norm" in text
    assert "results/m5_norm.done" in text
    assert "tee results/heldout_grid.md" not in text
    assert "tee results/heldout_grid_timeloss.md" not in text
    assert "two at a time" in text
    assert script.stat().st_mode & 0o111
