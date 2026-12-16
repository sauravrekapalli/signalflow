"""Types for scenarios, seeds, trips, and recorded results.

Constructors are the boundary. A TrainSeed cannot hold an evaluation integer,
and an EpisodeResult cannot describe a run that left vehicles unfinished.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

TRAIN_SEED_START = 0
TRAIN_SEED_STOP = 1_000_000
EVAL_SEED_START = 900_000_000


class NetworkLayout(Enum):
    SINGLE = "single"
    GRID_2X2 = "grid_2x2"


class DemandName(Enum):
    BALANCED = "balanced"
    RUSH_EW = "rush_ew"


class Direction(Enum):
    """Direction of travel, not the side of the map the vehicle enters from."""

    EAST = "east"
    NORTH = "north"
    SOUTH = "south"
    WEST = "west"


class ControllerName(Enum):
    FIXED_TIME = "fixed_time"


class TripEnding(Enum):
    ARRIVED = "arrived"
    UNFINISHED = "unfinished"
    TELEPORTED = "teleported"
    REMOVED = "removed"


class IncompleteEpisode(RuntimeError):
    """A run that cannot be entered in the results table."""


def _whole_seed(value: object, label: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int")
    return value


@dataclass(frozen=True, slots=True)
class TrainSeed:
    """Seed for demand used while tuning or training. Range [0, 1_000_000)."""

    value: int

    def __post_init__(self) -> None:
        value = _whole_seed(self.value, "TrainSeed")
        if not TRAIN_SEED_START <= value < TRAIN_SEED_STOP:
            raise ValueError(f"TrainSeed must be in [{TRAIN_SEED_START}, {TRAIN_SEED_STOP})")


@dataclass(frozen=True, slots=True)
class EvalSeed:
    """Held-out seed. Range [900_000_000, ...), disjoint from TrainSeed."""

    value: int

    def __post_init__(self) -> None:
        value = _whole_seed(self.value, "EvalSeed")
        if value < EVAL_SEED_START:
            raise ValueError(f"EvalSeed must be >= {EVAL_SEED_START}")


@dataclass(frozen=True, slots=True)
class Scenario:
    layout: NetworkLayout
    demand: DemandName
    horizon_s: int
    insert_end_s: int

    def __post_init__(self) -> None:
        if type(self.horizon_s) is not int or type(self.insert_end_s) is not int:
            raise TypeError("horizon_s and insert_end_s must be ints")
        if self.horizon_s <= 0:
            raise ValueError("horizon_s must be positive")
        if self.insert_end_s < 0 or self.insert_end_s > self.horizon_s:
            raise ValueError("insert_end_s must be in [0, horizon_s]")

    @property
    def name(self) -> str:
        return f"{self.layout.value}-{self.demand.value}"


@dataclass(frozen=True, slots=True)
class Corridor:
    """One straight movement from a fringe entrance to the opposite exit."""

    direction: Direction
    entry_edge: str
    edges: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Departure:
    depart_s: int
    direction: Direction
    entry_edge: str
    edges: tuple[str, ...]
    vehicle_id: str


@dataclass(frozen=True, slots=True)
class PhaseSpec:
    duration_s: float
    state: str


@dataclass(frozen=True, slots=True)
class SignalProgram:
    tls_id: str
    phases: tuple[PhaseSpec, ...]
    controlled_lanes: tuple[str, ...]

    @property
    def link_count(self) -> int:
        if not self.phases:
            return 0
        return len(self.phases[0].state)


@dataclass(frozen=True, slots=True)
class SignalObservation:
    tls_id: str
    time_s: float
    state: str


@dataclass(frozen=True, slots=True)
class NetworkReport:
    layout: NetworkLayout
    lane_count: int
    signals: tuple[SignalProgram, ...]
    observations: tuple[SignalObservation, ...]


@dataclass(frozen=True, slots=True)
class Trip:
    vehicle_id: str
    time_loss_s: float
    ending: TripEnding


@dataclass(frozen=True, slots=True)
class DelayMetrics:
    """Delay over arrived trips, plus counts of trips that did not finish cleanly.

    Unfinished and teleported trips stay in these counts. They are left out of
    the mean and the 95th percentile, because those trips have no completed
    travel time. A run is complete only when every trip arrived.
    """

    mean_time_loss_s: float | None
    p95_time_loss_s: float | None
    throughput: int
    unfinished: int
    teleports: int
    removed: int

    @property
    def complete(self) -> bool:
        return (
            self.throughput > 0
            and self.unfinished == 0
            and self.teleports == 0
            and self.removed == 0
            and self.mean_time_loss_s is not None
            and self.p95_time_loss_s is not None
        )


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    controller: ControllerName
    scenario: Scenario
    seed: EvalSeed
    mean_time_loss_s: float
    p95_time_loss_s: float
    throughput: int
    unfinished: int
    teleports: int
    removed: int
    config_hash: str
    git_commit: str

    def __post_init__(self) -> None:
        if type(self.seed) is not EvalSeed:
            raise TypeError("EpisodeResult.seed must be an EvalSeed")
        if self.throughput <= 0 or self.unfinished != 0 or self.teleports != 0 or self.removed != 0:
            raise IncompleteEpisode(
                "episode is not complete: "
                f"throughput={self.throughput} unfinished={self.unfinished} "
                f"teleports={self.teleports} removed={self.removed}"
            )
