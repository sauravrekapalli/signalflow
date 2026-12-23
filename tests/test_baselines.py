"""Held-out table for the four controllers.

Five seeds, 900000000 through 900000004. The same tuple is what
``signalflow-baselines`` prints. This test reruns those episodes.
"""

from pathlib import Path

from signalflow.domain import NetworkLayout
from signalflow.evaluate import HELDOUT_SEEDS, iter_baseline_rows
from signalflow.scenarios import official_scenarios

# mean, std, ci low, ci high, mean p95, std p95, mean throughput, std throughput.
_HELD_OUT = {
    ("single-balanced", "fixed_time"): (
        12.577,
        0.292,
        12.214,
        12.940,
        36.458,
        0.443,
        1057.200,
        32.081,
    ),
    ("single-balanced", "fixed_tuned"): (
        7.525,
        0.256,
        7.207,
        7.842,
        18.150,
        0.548,
        1057.200,
        32.081,
    ),
    ("single-balanced", "max_pressure"): (
        7.427,
        0.094,
        7.311,
        7.543,
        17.750,
        0.000,
        1057.200,
        32.081,
    ),
    ("single-balanced", "random"): (
        7.857,
        0.150,
        7.671,
        8.043,
        18.858,
        0.241,
        1057.200,
        32.081,
    ),
    ("single-rush_ew", "fixed_time"): (
        15.473,
        0.571,
        14.764,
        16.182,
        36.966,
        0.440,
        1582.400,
        35.508,
    ),
    ("single-rush_ew", "fixed_tuned"): (
        7.675,
        0.234,
        7.384,
        7.966,
        20.658,
        1.146,
        1582.400,
        35.508,
    ),
    ("single-rush_ew", "max_pressure"): (
        9.923,
        0.523,
        9.275,
        10.572,
        23.830,
        1.298,
        1582.400,
        35.508,
    ),
    ("single-rush_ew", "random"): (
        16.717,
        1.818,
        14.460,
        18.974,
        41.906,
        9.119,
        1582.400,
        35.508,
    ),
    ("grid_2x2-balanced", "fixed_time"): (
        19.672,
        0.321,
        19.273,
        20.071,
        37.614,
        0.188,
        2114.000,
        51.730,
    ),
    ("grid_2x2-balanced", "fixed_tuned"): (
        19.672,
        0.321,
        19.273,
        20.071,
        37.614,
        0.188,
        2114.000,
        51.730,
    ),
    ("grid_2x2-balanced", "max_pressure"): (
        14.661,
        0.230,
        14.375,
        14.946,
        31.182,
        0.550,
        2114.000,
        51.730,
    ),
    ("grid_2x2-balanced", "random"): (
        16.644,
        1.044,
        15.348,
        17.940,
        33.350,
        0.707,
        2114.000,
        51.730,
    ),
    ("grid_2x2-rush_ew", "fixed_time"): (
        26.875,
        0.660,
        26.056,
        27.694,
        49.234,
        1.371,
        3170.200,
        53.378,
    ),
    ("grid_2x2-rush_ew", "fixed_tuned"): (
        12.631,
        0.173,
        12.416,
        12.846,
        34.322,
        1.132,
        3170.200,
        53.378,
    ),
    ("grid_2x2-rush_ew", "max_pressure"): (
        21.616,
        2.061,
        19.058,
        24.174,
        45.598,
        4.587,
        3170.200,
        53.378,
    ),
    ("grid_2x2-rush_ew", "random"): (
        35.282,
        8.587,
        24.621,
        45.943,
        77.446,
        19.011,
        3170.200,
        53.378,
    ),
}


def test_heldout_seeds_are_not_training_seeds() -> None:
    assert [seed.value for seed in HELDOUT_SEEDS] == [
        900_000_000,
        900_000_001,
        900_000_002,
        900_000_003,
        900_000_004,
    ]


def test_baselines_on_heldout_seeds(tmp_path: Path) -> None:
    # Locked numbers cover single and 2x2. 3x3 baselines are scored on the Mac run.
    locked = tuple(
        spec for spec in official_scenarios() if spec.layout is not NetworkLayout.GRID_3X3
    )
    rows = list(iter_baseline_rows(locked, HELDOUT_SEEDS, tmp_path))
    assert len(rows) == len(_HELD_OUT)
    for row in rows:
        expected = _HELD_OUT[(row.scenario_name, row.controller.value)]
        actual = tuple(
            round(value, 3)
            for value in (
                row.mean_time_loss_s,
                row.std_time_loss_s,
                row.ci95_low_s,
                row.ci95_high_s,
                row.mean_p95_time_loss_s,
                row.std_p95_time_loss_s,
                row.mean_throughput,
                row.std_throughput,
            )
        )
        assert actual == expected
        assert row.n_complete == row.n_seeds == 5
        assert row.unfinished == 0
        assert row.teleports == 0
        assert row.removed == 0
