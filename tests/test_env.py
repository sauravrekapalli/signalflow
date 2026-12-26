from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    SHORT_MIN_GREEN_S,
    YELLOW_S,
    DemandName,
    EvalSeed,
    NetworkLayout,
    TrainSeed,
)
from signalflow.env import SignalEnv
from signalflow.metrics import parse_tripinfo, summarize
from signalflow.observe import GREEN_ELAPSED, IN_TRANSITION, MIN_GREEN, OBS_DIM, PHASE_EW, PHASE_NS
from signalflow.runner import run_episode
from signalflow.scenarios import scenario
from signalflow.signals import EW_GREEN, EW_YELLOW, NS_GREEN, NS_YELLOW

_SEED = EvalSeed(900_000_000)


def _short(**overrides: object) -> SignalEnv:
    spec = scenario(
        NetworkLayout.SINGLE,
        DemandName.BALANCED,
        horizon_s=int(overrides.get("horizon_s", 40)),
        insert_end_s=int(overrides.get("insert_end_s", 10)),
        min_green_s=int(overrides.get("min_green_s", MIN_GREEN_S)),
    )
    return SignalEnv(
        spec,
        decision_interval_s=int(overrides.get("decision_interval_s", 1)),
        control=bool(overrides.get("control", True)),
        work_dir=overrides.get("work_dir"),  # type: ignore[arg-type]
    )


def test_the_env_rejects_the_grid() -> None:
    import pytest

    spec = scenario(NetworkLayout.GRID_2X2, DemandName.BALANCED, horizon_s=10, insert_end_s=5)
    with pytest.raises(ValueError):
        SignalEnv(spec)


def test_gymnasium_checker_accepts_the_env() -> None:
    env = SignalEnv(
        scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=40, insert_end_s=10),
        decision_interval_s=5,
    )
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_same_seed_and_actions_match(tmp_path: Path) -> None:
    actions = [1, 0, 1, 0, 1, 0, 1, 0]
    first = _roll(tmp_path / "a", actions)
    second = _roll(tmp_path / "b", actions)
    assert first == second


def test_yellow_is_inserted_and_min_green_holds(tmp_path: Path) -> None:
    # Ask for east-west immediately, then ask to abort the yellow.
    actions = [1] * 10 + [0] * 20
    shown = _lights(tmp_path, actions)
    assert shown[:10] == (NS_GREEN,) * 10
    assert shown[10:14] == (NS_YELLOW,) * YELLOW_S
    assert shown[14:24] == (EW_GREEN,) * 10
    assert shown[24:28] == (EW_YELLOW,) * YELLOW_S


def test_max_green_is_enforced_on_sumo(tmp_path: Path) -> None:
    shown = _lights(tmp_path, [0] * (MAX_GREEN_S + YELLOW_S + 1))
    assert shown[:MAX_GREEN_S] == (NS_GREEN,) * MAX_GREEN_S
    assert shown[MAX_GREEN_S : MAX_GREEN_S + YELLOW_S] == (NS_YELLOW,) * YELLOW_S
    assert shown[MAX_GREEN_S + YELLOW_S] == EW_GREEN


def test_reset_observation_is_north_south_green(tmp_path: Path) -> None:
    env = _short(work_dir=tmp_path, horizon_s=20, insert_end_s=5)
    try:
        observation, info = env.reset(options={"demand_seed": TrainSeed(0)})
        assert observation.shape == (OBS_DIM,)
        assert observation.dtype == np.float32
        assert observation[PHASE_NS] == 1.0
        assert observation[PHASE_EW] == 0.0
        assert observation[MIN_GREEN] == 0.0
        assert observation[IN_TRANSITION] == 0.0
        assert observation[GREEN_ELAPSED] == 0.0
        assert info["ryg"] == NS_GREEN
        assert env.approach_lane_ids == (
            "bottom0A0_0",
            "left0A0_0",
            "right0A0_0",
            "top0A0_0",
        )
    finally:
        env.close()


def test_the_shorter_minimum_opens_the_switch_after_seven_seconds(tmp_path: Path) -> None:
    env = _short(work_dir=tmp_path, min_green_s=SHORT_MIN_GREEN_S)
    try:
        env.reset(options={"demand_seed": TrainSeed(0)})
        rows = [env.step(1)[0] for _ in range(7)]
    finally:
        env.close()
    assert [row[MIN_GREEN] for row in rows] == [0.0] * 5 + [1.0] * 2
    assert [row[IN_TRANSITION] for row in rows] == [0.0] * 6 + [1.0]


def test_static_mode_matches_the_runner_and_writes_tripinfo(tmp_path: Path) -> None:
    spec = scenario(
        NetworkLayout.SINGLE,
        DemandName.BALANCED,
        horizon_s=200,
        insert_end_s=40,
    )
    expected = run_episode(spec, _SEED, tmp_path / "runner")
    env = SignalEnv(spec, decision_interval_s=5, control=False, work_dir=tmp_path / "env")
    try:
        _env, info = _run_until_stop(env, _SEED)
        assert info["trips"] == expected
        from_file = parse_tripinfo(env.tripinfo_path)
        assert from_file == expected
        assert summarize(from_file).complete
    finally:
        env.close()


def test_static_mode_matches_the_official_single_balanced_delay(tmp_path: Path) -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED)
    env = SignalEnv(spec, decision_interval_s=30, control=False, work_dir=tmp_path)
    try:
        _env, info = _run_until_stop(env, _SEED)
        metrics = summarize(info["trips"])
        assert metrics.throughput == 1029
        assert round(metrics.mean_time_loss_s or 0, 3) == 12.704
        assert round(metrics.p95_time_loss_s or 0, 3) == 36.750
        assert metrics.unfinished == 0
    finally:
        env.close()


def _roll(work: Path, actions: list[int]) -> list[tuple[bytes, float]]:
    env = _short(work_dir=work, horizon_s=30, insert_end_s=8)
    try:
        env.reset(seed=1, options={"demand_seed": TrainSeed(4)})
        out = []
        for action in actions:
            observation, reward, _terminated, truncated, _info = env.step(action)
            out.append((observation.tobytes(), reward))
            assert truncated is False
        return out
    finally:
        env.close()


def _lights(work: Path, actions: list[int]) -> tuple[str, ...]:
    env = _short(work_dir=work, horizon_s=len(actions) + 5, insert_end_s=0)
    try:
        env.reset(options={"demand_seed": TrainSeed(0)})
        shown = []
        for action in actions:
            _observation, _reward, _terminated, truncated, info = env.step(action)
            assert truncated is False
            shown.append(info["ryg"])
        return tuple(shown)
    finally:
        env.close()


def _run_until_stop(env: SignalEnv, seed: EvalSeed) -> tuple[SignalEnv, dict]:
    env.reset(options={"demand_seed": seed})
    info: dict = {}
    truncated = False
    while not truncated:
        _observation, _reward, _terminated, truncated, info = env.step(0)
    return env, info
