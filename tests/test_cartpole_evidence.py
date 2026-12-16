"""The committed CartPole run is the solve check. CI does not retrain it."""

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def test_committed_cartpole_mean_clears_475() -> None:
    summary = json.loads((_ROOT / "results" / "cartpole" / "summary.json").read_text())
    assert summary["deterministic"] is True
    assert summary["episodes"] == 20
    assert summary["mean_return"] >= 475
    figure = _ROOT / "results" / "figures" / "cartpole-ppo-scratch.png"
    assert figure.read_bytes().startswith(b"\x89PNG")
