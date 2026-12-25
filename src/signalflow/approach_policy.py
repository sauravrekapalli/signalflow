"""One network for every light: what it sees of the streets around it, and its scores.

The unit is a road that ends at a light, not a junction. Each road is described
by the same ``INPUTS`` numbers: where its cars are, how slow they are and which
of them will turn, the lights and cars one and two junctions away in both
directions, and the lengths of the streets. Nothing depends on the size of the
grid or on the length of a block, so the same weights work on any grid of
one-lane streets.

Positions are kept as cars per cell. A cell is the distance a car drives in one
second at the speed limit, so cell 10 is ten seconds from the stop line. A car
between two cell centers counts for both in proportion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from signalflow.approach_lights import GREENS, RoadGreen, RoadLight, allowed
from signalflow.domain import MAX_GREEN_S
from signalflow.scenarios import MIN_GAP_M, VEHICLE_LENGTH_M, _sumolib

SPEED_LIMIT_M_S = 13.89
HALT_SPEED_M_S = 0.1
NEAR_CELLS = 29  # the road itself, up to 400 m
FAR_CELLS = 14  # roads around it, the last 200 m before their light
RIGHT, STRAIGHT, LEFT = range(3)  # SUMO's connection order for one road
INPUTS = 265

_SPACING_M = VEHICLE_LENGTH_M + MIN_GAP_M
_LENGTH_BINS = 13  # overlapping, 25 m apart from 100 to 400 m


@dataclass(frozen=True, slots=True)
class CarView:
    """What a light may know about one car. ``turn`` is its turn at the next light."""

    lane: str
    position_m: float
    speed_m_s: float
    turn: int


@dataclass(frozen=True, slots=True)
class _Place:
    """Where a lane is: on ``road``, or inside a junction and leading to ``road``."""

    road: int | None
    length_m: float
    rest_m: float = 0.0  # from the end of this lane to the end of ``road``
    origin: int | None = None  # the road a car inside a junction came from
    part: int = 0  # its turn there. A left turn has a second part, after the point where it waits


class StreetMap:
    """Roads and their neighbors, read once from the network file.

    Road ``4 * j + k`` is road ``k`` of the ``j``-th light, in the order of
    ``approach_lights.ROADS``.
    """

    def __init__(self, net_path: Path) -> None:
        net = _sumolib().net.readNet(str(net_path), withInternal=True)
        nodes = [node for node in net.getNodes() if node.getType() == "traffic_light"]
        self.lights = tuple(sorted(node.getID() for node in nodes))
        links = {}
        for j, light in enumerate(self.lights):
            for link in net.getNode(light).getConnections():
                if link.getTLLinkIndex() >= 0:
                    links[4 * j + link.getTLLinkIndex() // 3, link.getTLLinkIndex() % 3] = link
        n = 4 * len(self.lights)
        self.lanes = tuple(links[r, STRAIGHT].getFromLane().getID() for r in range(n))
        self.lengths = tuple(links[r, STRAIGHT].getFromLane().getLength() for r in range(n))
        index = {lane: r for r, lane in enumerate(self.lanes)}
        # ahead[r][turn] is the road that turn leads to. behind[r][turn] is the road it comes from.
        to = {link: index.get(links[link].getToLane().getID()) for link in links}
        self.ahead = [[to[r, turn] for turn in range(3)] for r in range(n)]
        self.behind: list[list[int | None]] = [[None] * 3 for _ in range(n)]
        self._places = {lane: _Place(r, self.lengths[r]) for lane, r in index.items()}
        inner = {}
        for link in (c for node in nodes for c in node.getConnections()):
            if link.getFromLane().getID().startswith(":"):
                inner[link.getFromLane().getID()] = link.getViaLaneID()
        for (r, turn), link in links.items():
            road = self.ahead[r][turn]
            if road is not None:
                self.behind[road][turn] = r
            path, via = [], link.getViaLaneID()
            while via:
                path.append(via)
                via = inner[via]
            rest = 0.0 if road is None else self.lengths[road]
            for k in reversed(range(len(path))):
                length = net.getLane(path[k]).getLength()
                self._places[path[k]] = _Place(road, length, rest, r, turn + k)
                rest += length

    def observe(self, cars: list[CarView], lights: dict[str, RoadLight]) -> np.ndarray:
        """``INPUTS`` numbers for every road, as float32 with shape ``(roads, INPUTS)``."""

        n = len(self.lanes)
        cells = np.zeros((n, 4, NEAR_CELLS + 1))  # cars, how slow they are, left turns, right turns
        crossing = np.zeros((n, 4))
        count, halted, room = np.zeros(n), np.zeros(n), np.ones(n)
        for car in cars:
            place = self._places.get(car.lane)
            if place is None:
                continue
            stopped = car.speed_m_s < HALT_SPEED_M_S
            if place.origin is None:
                count[place.road] += 1
                halted[place.road] += stopped
                back = max(0.0, car.position_m - VEHICLE_LENGTH_M) / 50
                room[place.road] = min(room[place.road], back)
            else:
                crossing[place.origin, place.part] += 1
                if place.part == LEFT and stopped:
                    crossing[place.origin, LEFT + 1] += 1
            if place.road is None:
                continue
            to_light_m = place.length_m - car.position_m + place.rest_m
            at = min(max(to_light_m / SPEED_LIMIT_M_S - 0.5, 0.0), NEAR_CELLS - 1)
            cell = int(at)
            slow = max(0.0, 1 - car.speed_m_s / SPEED_LIMIT_M_S)
            for kind, weight in (
                (0, 1.0),
                (1, slow),
                (2, float(car.turn == LEFT)),
                (3, float(car.turn == RIGHT)),
            ):
                cells[place.road, kind, cell] += (cell + 1 - at) * weight
                cells[place.road, kind, cell + 1] += (at - cell) * weight
        cells = np.minimum(cells[:, :, :NEAR_CELLS] * (_SPACING_M / SPEED_LIMIT_M_S), 1.0)
        fits = np.array(self.lengths) / _SPACING_M
        state = [lights[light] for light in self.lights]
        lamps = np.array([_lamp(state[r // 4], r % 4) for r in range(n)])
        rows = [
            self._row(r, cells, lamps, room, crossing[r], state[r // 4])
            + [min(1.0, count[r] / fits[r]), min(1.0, halted[r] / fits[r])]
            + [float(self._next(r, steps) is not None) for steps in (-1, 1, 2, -2)]
            for r in range(n)
        ]
        return np.array(rows, dtype=np.float32)

    def _row(self, r, cells, lamps, room, crossing, light: RoadLight) -> list[float]:
        behind, ahead, after, before = (self._next(r, steps) for steps in (-1, 1, 2, -2))
        feeders = [self.behind[r][turn] for turn in (STRAIGHT, LEFT, RIGHT)]
        beside = np.zeros(FAR_CELLS)
        if ahead is not None:
            first = ahead - ahead % 4
            for k in (1, 3):
                beside += cells[first + (ahead + k) % 4, 0, :FAR_CELLS]
        red_s = 0 if light.shows_green(r % 4) else min(light.red_s[r % 4], 180)
        return [
            *cells[r].ravel(),
            *(x for f in feeders for x in _far(cells, f)),
            *(x for f in feeders for x in _of(lamps, f)),
            *_far(cells, ahead),
            *_of(lamps, ahead),
            *beside,
            *_far(cells, after),
            *_of(lamps, after),
            *_of(lamps, before),
            *_bins(self.lengths[r]),
            *(_bins(self.lengths[ahead]) if ahead is not None else [0.0] * _LENGTH_BINS),
            *(0.0 if s is None else self.lengths[s] / 400 for s in (r, ahead, behind, after)),
            *(1.0 if to is None else room[to] for to in self.ahead[r]),
            *crossing,
            *lamps[r],
            red_s / 60,
        ]

    def _next(self, r: int, steps: int) -> int | None:
        """The road reached by driving straight on for ``steps`` lights, backwards if negative."""

        step = self.ahead if steps > 0 else self.behind
        road: int | None = r
        for _ in range(abs(steps)):
            road = None if road is None else step[road][STRAIGHT]
        return road


def _far(cells: np.ndarray, road: int | None) -> np.ndarray:
    return np.zeros(FAR_CELLS) if road is None else cells[road, 0, :FAR_CELLS]


def _of(lamps: np.ndarray, road: int | None) -> np.ndarray:
    return np.zeros(3) if road is None else lamps[road]


def _lamp(light: RoadLight, road: int) -> tuple[float, float, float]:
    """Green, yellow, and how long the green has been shown."""

    if light.shows_green(road):
        return 1.0, 0.0, light.green_s[road] / MAX_GREEN_S
    return 0.0, float(light.shows_yellow(road)), 0.0


def _bins(length_m: float) -> list[float]:
    at = min(max((length_m - 100) / 25, 0.0), _LENGTH_BINS - 1)
    return [max(0.0, 1 - abs(at - k)) for k in range(_LENGTH_BINS)]


class ApproachNet(nn.Module):
    """Scores for the six greens of a light from the inputs of its four roads.

    One encoder reads every road, together with the cars and left turns that
    come from the facing side. A green's score then depends on the roads it
    serves, on the facing road when that one stays red, and on the crossing
    roads. The same weights serve all greens and all sides, so a street plan
    turned by 90 degrees gets the same decisions.
    """

    def __init__(self, first: int = 64, second: int = 64, hidden: int = 128, hold: float = 2.0):
        super().__init__()
        self.sizes, self.hold = (first, second, hidden), hold
        self.e1 = nn.Linear(INPUTS + 2 * NEAR_CELLS, first)
        self.e2 = nn.Linear(first, second)
        self.served = nn.Linear(second, hidden, bias=False)
        self.facing = nn.Linear(second, hidden, bias=False)
        self.crossing = nn.Linear(second, hidden, bias=False)
        self.change = nn.Linear(3, hidden)
        self.score = nn.Linear(hidden, 1, bias=False)
        role = torch.zeros(3, len(GREENS), 4)
        for g, green in enumerate(GREENS):
            for road in range(4):
                kind = 0 if road in green.value else 1 if road % 2 == green.value[0] % 2 else 2
                role[kind, g, road] = 1
        now = [
            [[a is b, len(b.value) == 2, not set(a.value) <= set(b.value)] for b in GREENS]
            for a in GREENS
        ]
        self.register_buffer("role", role, persistent=False)
        self.register_buffer("now", torch.tensor(now, dtype=torch.float32), persistent=False)

    def forward(self, inputs: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """``inputs`` is ``(lights, 4, INPUTS)`` and ``current`` the index of each green."""

        facing = inputs[:, [2, 3, 0, 1]]
        coming = [facing[..., :NEAR_CELLS], facing[..., LEFT * NEAR_CELLS : 3 * NEAR_CELLS]]
        roads = torch.tanh(self.e2(torch.tanh(self.e1(torch.cat([inputs, *coming], -1)))))
        change = self.now[current]
        total = self.change(change)
        for role, layer in zip(self.role, (self.served, self.facing, self.crossing), strict=True):
            total = total + torch.einsum("gr,lrh->lgh", role, layer(roads))
        return self.score(torch.tanh(total)).squeeze(-1) + self.hold * change[..., 0]


class ApproachPolicy:
    """Asks every light for the allowed green with the highest score, once a second."""

    def __init__(self, net: ApproachNet) -> None:
        self.net = net.eval()

    @classmethod
    def load(cls, path: Path) -> ApproachPolicy:
        saved = torch.load(path, weights_only=True)
        net = ApproachNet(*saved["sizes"], hold=saved["hold"])
        net.load_state_dict(saved["net"])
        return cls(net)

    def save(self, path: Path) -> None:
        net = {name: value.clone() for name, value in self.net.state_dict().items()}
        torch.save({"sizes": self.net.sizes, "hold": self.net.hold, "net": net}, path)

    def requests(
        self, streets: StreetMap, cars: list[CarView], lights: dict[str, RoadLight]
    ) -> dict[str, RoadGreen]:
        options = [allowed(lights[light]) for light in streets.lights]
        chosen = {
            light: greens[0] if greens else lights[light].green
            for light, greens in zip(streets.lights, options, strict=True)
        }
        open_ = [j for j, greens in enumerate(options) if len(greens) > 1]
        if open_:
            seen = torch.from_numpy(streets.observe(cars, lights)).view(-1, 4, INPUTS)[open_]
            now = torch.tensor([GREENS.index(lights[streets.lights[j]].green) for j in open_])
            with torch.no_grad():
                scores = self.net(seen, now)
            for row, j in zip(scores.tolist(), open_, strict=True):
                best = max(options[j], key=lambda green: row[GREENS.index(green)])
                chosen[streets.lights[j]] = best
        return chosen
