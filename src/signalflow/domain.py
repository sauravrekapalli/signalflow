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

# Yellow matches the static program written by netgenerate. Min and max green
# are the safety bounds the environment enforces. A plan outside them cannot
# be constructed.
MIN_GREEN_S = 10
MAX_GREEN_S = 60
YELLOW_S = 4
# The minimum green of the benchmark's second version. The first keeps MIN_GREEN_S.
SHORT_MIN_GREEN_S = 7


class NetworkLayout(Enum):
    SINGLE = "single"
    GRID_2X2 = "grid_2x2"
    GRID_3X3 = "grid_3x3"

    @property
    def grid_size(self) -> tuple[int, int]:
        """Junction columns and rows. SINGLE is 1x1 for netgenerate."""

        if self is NetworkLayout.SINGLE:
            return (1, 1)
        if self is NetworkLayout.GRID_2X2:
            return (2, 2)
        if self is NetworkLayout.GRID_3X3:
            return (3, 3)
        raise AssertionError(self)

    @property
    def is_grid(self) -> bool:
        """True when more than one junction shares the network."""

        columns, rows = self.grid_size
        return columns * rows > 1


class DemandName(Enum):
    BALANCED = "balanced"
    RUSH_EW = "rush_ew"
    RUSH_NS = "rush_ns"
    # East-west rush, then balanced, then north-south rush, a third of the hour each.
    SHIFTING = "shifting"


class Direction(Enum):
    """Direction of travel, not the side of the map the vehicle enters from."""

    EAST = "east"
    NORTH = "north"
    SOUTH = "south"
    WEST = "west"


class ControllerName(Enum):
    FIXED_TIME = "fixed_time"
    FIXED_TUNED = "fixed_tuned"
    FIXED_SWITCHING = "fixed_switching"
    MAX_PRESSURE = "max_pressure"
    RANDOM = "random"
    PPO = "ppo"
    PPO_SCRATCH = "ppo_scratch"
    PPO_INDEPENDENT = "ppo_independent"
    PPO_SHARED = "ppo_shared"
    PPO_NEIGHBORS = "ppo_neighbors"


class GreenPhase(Enum):
    """The two greens this network can show.

    A four-phase signal would split through and left. These networks have one
    lane on each approach and a permissive left, and every vehicle goes
    straight. A protected left needs a second lane. Until then the only greens
    are north-south and east-west, and this enum cannot name another one.
    """

    NS = "ns"
    EW = "ew"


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
    min_green_s: int = MIN_GREEN_S
    # SUMO's default drivers, who dawdle and want different speeds, instead of identical ones.
    imperfect_drivers: bool = False

    def __post_init__(self) -> None:
        if type(self.horizon_s) is not int or type(self.insert_end_s) is not int:
            raise TypeError("horizon_s and insert_end_s must be ints")
        if self.horizon_s <= 0:
            raise ValueError("horizon_s must be positive")
        if self.insert_end_s < 0 or self.insert_end_s > self.horizon_s:
            raise ValueError("insert_end_s must be in [0, horizon_s]")
        if self.min_green_s not in (MIN_GREEN_S, SHORT_MIN_GREEN_S):
            raise ValueError(f"min_green_s must be {MIN_GREEN_S} or {SHORT_MIN_GREEN_S}")

    @property
    def name(self) -> str:
        name = f"{self.layout.value}-{self.demand.value}"
        if self.min_green_s != MIN_GREEN_S:
            name = f"{name}-green{self.min_green_s}"
        return f"{name}-imperfect" if self.imperfect_drivers else name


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


@dataclass(frozen=True, slots=True)
class Serving:
    """Green is showing.

    ``elapsed_s`` is how many seconds of this green have already been displayed.
    The second about to be simulated is not included, so a green starts at 0.
    """

    phase: GreenPhase
    elapsed_s: int

    def __post_init__(self) -> None:
        if type(self.elapsed_s) is not int:
            raise TypeError("elapsed_s must be an int")
        if not 0 <= self.elapsed_s < MAX_GREEN_S:
            raise ValueError(f"elapsed_s must be in [0, {MAX_GREEN_S})")


@dataclass(frozen=True, slots=True)
class Changing:
    """Yellow is showing, from ``origin`` toward ``destination``.

    ``remaining_s`` counts the yellow seconds still to display, including the
    current one. The two phases are different, so a yellow from a phase to
    itself cannot be built.
    """

    origin: GreenPhase
    destination: GreenPhase
    remaining_s: int

    def __post_init__(self) -> None:
        if self.origin is self.destination:
            raise ValueError("yellow connects two different greens")
        if type(self.remaining_s) is not int:
            raise TypeError("remaining_s must be an int")
        if not 1 <= self.remaining_s <= YELLOW_S:
            raise ValueError(f"remaining_s must be in [1, {YELLOW_S}]")


SignalState = Serving | Changing


@dataclass(frozen=True, slots=True)
class SeedScore:
    """One held-out episode. Delay is present only when every trip arrived.

    An unfinished seed stays in the table as counts. It does not contribute a
    mean. Averaging the seeds that happened to finish would hide the failure.
    """

    controller: ControllerName
    scenario: Scenario
    seed: EvalSeed
    mean_time_loss_s: float | None
    p95_time_loss_s: float | None
    throughput: int
    unfinished: int
    teleports: int
    removed: int

    def __post_init__(self) -> None:
        if type(self.seed) is not EvalSeed:
            raise TypeError("SeedScore.seed must be an EvalSeed")
        if (self.mean_time_loss_s is None) != (self.p95_time_loss_s is None):
            raise ValueError("mean and p95 are recorded together")
        if self.mean_time_loss_s is None:
            return
        if self.throughput <= 0 or self.unfinished != 0 or self.teleports != 0 or self.removed != 0:
            raise ValueError("delay is recorded only for a complete episode")
