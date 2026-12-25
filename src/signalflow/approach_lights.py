"""Six greens for one-lane approaches: both roads of an axis, or one road alone.

``signals`` has two greens because its cars all go straight. A car that waits
to turn left holds up the whole lane behind it. When the road facing it turns
red a few seconds earlier, that car can go. These lights allow that.

The rules are those of ``signals``. A road's green lasts ``MIN_GREEN_S`` to
``MAX_GREEN_S`` seconds and ends with ``YELLOW_S`` seconds of yellow. A road
that keeps its green through a change shows no yellow. A controller that only
asks for the two axis greens gets exactly the strings of ``signals.advance``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from signalflow.domain import MAX_GREEN_S, MIN_GREEN_S, YELLOW_S, Direction

# SUMO's connection order on every generated junction, by direction of travel.
ROADS = (Direction.SOUTH, Direction.WEST, Direction.NORTH, Direction.EAST)


class RoadGreen(Enum):
    """Which roads have green, as positions in ``ROADS``."""

    NORTH_SOUTH = (0, 2)
    EAST_WEST = (1, 3)
    SOUTHBOUND = (0,)
    WESTBOUND = (1,)
    NORTHBOUND = (2,)
    EASTBOUND = (3,)


GREENS = tuple(RoadGreen)


@dataclass(frozen=True, slots=True)
class RoadLight:
    """One junction's light. ``yellow_s`` counts the yellow seconds still to show.

    ``green_s`` is how long each road's green has been shown. ``red_s`` counts
    the seconds since it ended. ``following`` is the green after the yellow.
    """

    green: RoadGreen = RoadGreen.NORTH_SOUTH
    following: RoadGreen | None = None
    yellow_s: int = 0
    green_s: tuple[int, ...] = (0, 0, 0, 0)
    red_s: tuple[int, ...] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        if (self.following is None) != (self.yellow_s == 0):
            raise ValueError("a yellow leads to another green")
        if not 0 <= self.yellow_s <= YELLOW_S:
            raise ValueError(f"yellow_s must be in [0, {YELLOW_S}]")

    def shows_green(self, road: int) -> bool:
        kept = self.following is None or road in self.following.value
        return road in self.green.value and kept

    def shows_yellow(self, road: int) -> bool:
        return road in self.green.value and not self.shows_green(road)


def phase_string(light: RoadLight) -> str:
    """Right, straight, and left for each road. A left turn yields unless the facing road is red."""

    text = ""
    for road in range(4):
        if light.shows_green(road):
            text += "GGg" if (road + 2) % 4 in light.green.value else "GGG"
        else:
            text += "yyy" if light.shows_yellow(road) else "rrr"
    return text


def allowed(light: RoadLight) -> tuple[RoadGreen, ...]:
    """Greens a controller may ask for now. Empty during yellow."""

    if light.yellow_s:
        return ()
    found = []
    for option in GREENS:
        shown = [(road in option.value, light.green_s[road] + 1) for road in light.green.value]
        if all(s < MAX_GREEN_S if keeps else s >= MIN_GREEN_S for keeps, s in shown):
            found.append(option)
    return tuple(found) or (light.green,)


def advance(light: RoadLight, requested: RoadGreen) -> RoadLight:
    """State for the next second, after ``light`` has been displayed once.

    A request that is not allowed is replaced by the current green, or by the
    other axis when the current green has reached its maximum.
    """

    lit = light.green.value
    if light.following is not None:
        kept = [road for road in lit if road in light.following.value]
        green_s, red_s = _count(light, kept)
        if light.yellow_s > 1:
            return RoadLight(light.green, light.following, light.yellow_s - 1, green_s, red_s)
        starts = [road for road in light.following.value if road not in lit]
        return RoadLight(light.following, None, 0, *_reset(green_s, red_s, starts))
    options = allowed(light)
    if requested not in options:
        across = RoadGreen.EAST_WEST if 0 in lit or 2 in lit else RoadGreen.NORTH_SOUTH
        requested = next(g for g in (light.green, across, *options) if g in options)
    green_s, red_s = _count(light, lit)
    if requested is light.green:
        return RoadLight(light.green, None, 0, green_s, red_s)
    ends = [road for road in lit if road not in requested.value]
    if ends:
        return RoadLight(light.green, requested, YELLOW_S, *_reset(green_s, red_s, ends))
    starts = [road for road in requested.value if road not in lit]
    return RoadLight(requested, None, 0, *_reset(green_s, red_s, starts))


def _count(light: RoadLight, lit) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """One more second of green for the lit roads and of red for the others."""

    return (
        tuple(s + (road in lit) for road, s in enumerate(light.green_s)),
        tuple(s + (road not in lit) for road, s in enumerate(light.red_s)),
    )


def _reset(green_s, red_s, roads) -> tuple[tuple[int, ...], tuple[int, ...]]:
    return tuple(
        tuple(0 if road in roads else s for road, s in enumerate(row)) for row in (green_s, red_s)
    )
