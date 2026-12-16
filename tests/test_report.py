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
