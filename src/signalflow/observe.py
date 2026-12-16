"""Local observation vector and the waiting-time reward.

The vector is one intersection. A later 2x2 agent can call the same function
per junction and append the neighbors' queue features. Those features are not
in this vector.

The reward is the negative change in accumulated waiting time on the incoming
lanes, which is the signal used by SUMO-RL. It is a training signal. The
number in the results table is still tripinfo ``timeLoss``.
"""

from __future__ import annotations

import numpy as np

from signalflow.domain import (
    MAX_GREEN_S,
    Changing,
    Direction,
    GreenPhase,
    Serving,
    SignalState,
)
from signalflow.scenarios import MIN_GAP_M, VEHICLE_LENGTH_M
from signalflow.signals import min_green_open

# phase one-hot (NS, EW), min-green flag, yellow flag, 4 densities, 4 queues,
# then the fraction of max green already shown. The last feature is the clock.
# Without it, a 5 s decision at the start of a green looks like the decision
# that is allowed to end the green, and a phase-only policy always takes min green.
PHASE_NS = 0
PHASE_EW = 1
MIN_GREEN = 2
IN_TRANSITION = 3
DENSITY_START = 4
N_APPROACHES = 4
QUEUE_START = DENSITY_START + N_APPROACHES
GREEN_ELAPSED = QUEUE_START + N_APPROACHES
OBS_DIM = GREEN_ELAPSED + 1

# Compass order for the 2x2. Slot 0 is the northbound approach at every junction.
# Sorted lane ids are not that order: on the generated grid they put south,
# north, east, and east in slot 0 at A0, A1, B0, and B1. A shared policy would
# then be four different permutations. The single-intersection env keeps the
# sorted order, because its checkpoints were trained that way.
APPROACH_ORDER = (Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST)
NEIGHBOR_DIM = N_APPROACHES * len(APPROACH_ORDER)
GRID_OBS_DIM = OBS_DIM + NEIGHBOR_DIM

_SPACING_M = VEHICLE_LENGTH_M + MIN_GAP_M


def lane_capacity(length_m: float) -> float:
    if length_m <= 0:
        raise ValueError("lane length must be positive")
    return length_m / _SPACING_M


def occupancy(count: int, length_m: float) -> float:
    """Count divided by how many stopped cars fit, clipped to [0, 1]."""

    if count < 0:
        raise ValueError("count must be non-negative")
    return min(1.0, count / lane_capacity(length_m))


def observation_vector(
    state: SignalState,
    density: tuple[float, ...],
    queue: tuple[float, ...],
    horizon_s: int = 1,
) -> np.ndarray:
    """Float32 vector in ``[0, 1]`` for one intersection.

    During yellow the one-hot is the green that just ended. ``IN_TRANSITION``
    is 1 for that second, and ``GREEN_ELAPSED`` is 0 because the next green
    has not started. Lane order is the sorted approach-lane ids.
    ``GREEN_ELAPSED`` is ``elapsed_s / MAX_GREEN_S`` while a green is showing.
    ``horizon_s`` is how long the action is held. The min-green flag is true
    when that hold can leave the green, not merely when the next second can.
    """

    if len(density) != N_APPROACHES or len(queue) != N_APPROACHES:
        raise ValueError(f"expected {N_APPROACHES} lanes, got {len(density)} and {len(queue)}")
    if isinstance(state, Serving):
        phase = state.phase
        transitioning = 0.0
        elapsed = state.elapsed_s / MAX_GREEN_S
    elif isinstance(state, Changing):
        phase = state.origin
        transitioning = 1.0
        elapsed = 0.0
    else:
        raise AssertionError(type(state))
    values = [
        1.0 if phase is GreenPhase.NS else 0.0,
        1.0 if phase is GreenPhase.EW else 0.0,
        1.0 if min_green_open(state, horizon_s) else 0.0,
        transitioning,
        *density,
        *queue,
        elapsed,
    ]
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (OBS_DIM,) or float(vector.min()) < 0.0 or float(vector.max()) > 1.0:
        raise ValueError("observation left the unit box")
    return vector


def neighbor_observation(
    local: np.ndarray,
    neighbor_queues: tuple[tuple[float, ...] | None, ...],
) -> np.ndarray:
    """Local vector, then each neighbor's four queues in ``APPROACH_ORDER``.

    ``None`` is a missing neighbor (the corner has no junction that way) and
    contributes four zeros. The local prefix is unchanged, so the neighbor
    arm is the shared observation plus one block.
    """

    local = np.asarray(local, dtype=np.float32)
    if local.shape != (OBS_DIM,):
        raise ValueError(f"local observation must have shape {(OBS_DIM,)}")
    if len(neighbor_queues) != len(APPROACH_ORDER):
        raise ValueError(f"expected {len(APPROACH_ORDER)} neighbor slots")
    blocks: list[float] = []
    for queues in neighbor_queues:
        if queues is None:
            blocks.extend([0.0] * N_APPROACHES)
            continue
        if len(queues) != N_APPROACHES:
            raise ValueError(f"a neighbor has {len(queues)} queues, expected {N_APPROACHES}")
        blocks.extend(float(value) for value in queues)
    vector = np.concatenate([local, np.asarray(blocks, dtype=np.float32)])
    if vector.shape != (GRID_OBS_DIM,) or float(vector.min()) < 0.0 or float(vector.max()) > 1.0:
        raise ValueError("neighbor observation left the unit box")
    return vector


def delay_reward(waiting_before: float, waiting_after: float) -> float:
    """``r = -(W_t - W_{t-1})``.

    ``W`` is the sum of accumulated waiting time on the incoming lanes. A step
    that drains the queue is positive. This is not ``timeLoss``.
    """

    return float(waiting_before - waiting_after)
