"""Fixed plans, max-pressure, and a seeded random policy.

Each controller answers one question per simulated second: which green should
this junction be moving toward. The state machine in ``signals.advance`` turns
that answer into a legal light. Controllers do not emit yellow or a raw phase
string.

The runner calls ``request`` once per junction per second, junctions in sorted
id order. Random draws depend on that order.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    SHORT_MIN_GREEN_S,
    YELLOW_S,
    ControllerName,
    EvalSeed,
    GreenPhase,
    Serving,
    SignalState,
    TrainSeed,
)
from signalflow.signals import scheduled_request, state_at


class SignalController(Protocol):
    name: ControllerName
    reads_pressure: bool

    def initial_state(self, tls_id: str) -> SignalState: ...

    def request(
        self,
        time_s: int,
        tls_id: str,
        state: SignalState,
        pressure: Mapping[GreenPhase, int],
    ) -> GreenPhase: ...


@dataclass(frozen=True, slots=True)
class FixedPlan:
    """One green split and a two-axis offset.

    ``ew_offset_s`` is the per-column advance (column A is 0, B is one step,
    C is two). ``ns_offset_s`` is the per-row advance (row 0 is 0). Positive
    means that junction's clock is ahead, so its green starts earlier. An
    eastbound wave uses a negative east-west offset. The cycle length is the
    two greens plus two yellows. It is not a separate knob.
    """

    ns_green_s: int
    ew_green_s: int
    ew_offset_s: int = 0
    ns_offset_s: int = 0

    def __post_init__(self) -> None:
        for name in ("ns_green_s", "ew_green_s", "ew_offset_s", "ns_offset_s"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} must be an int")
        for name in ("ns_green_s", "ew_green_s"):
            value = getattr(self, name)
            if not MIN_GREEN_S <= value <= MAX_GREEN_S:
                raise ValueError(f"{name} must be in [{MIN_GREEN_S}, {MAX_GREEN_S}]")

    @property
    def cycle_s(self) -> int:
        return self.ns_green_s + self.ew_green_s + 2 * YELLOW_S

    def offset_for(self, tls_id: str) -> int:
        column, row = _column_and_row(tls_id)
        return column * self.ew_offset_s + row * self.ns_offset_s

    def timing_for(self, tls_id: str) -> tuple[int, int, int]:
        """North-south green, east-west green, and offset at one junction."""

        return self.ns_green_s, self.ew_green_s, self.offset_for(tls_id)


@dataclass(frozen=True, slots=True)
class GridPlan:
    """One cycle, with a split and an offset for every junction.

    Both tuples follow ``junction_ids``: up column A, then column B. A positive
    offset means what it means in ``FixedPlan``. Greens may be as short as the
    second version of the benchmark allows.
    """

    cycle_s: int
    ns_greens_s: tuple[int, ...]
    offsets_s: tuple[int, ...]

    def __post_init__(self) -> None:
        count = len(self.ns_greens_s)
        if count == 0 or math.isqrt(count) ** 2 != count or len(self.offsets_s) != count:
            raise ValueError("a square grid needs one green and one offset per junction")
        for ns_green_s in self.ns_greens_s:
            for value in (ns_green_s, self.cycle_s - ns_green_s - 2 * YELLOW_S):
                if not SHORT_MIN_GREEN_S <= value <= MAX_GREEN_S:
                    raise ValueError(f"greens must be in [{SHORT_MIN_GREEN_S}, {MAX_GREEN_S}]")

    def timing_for(self, tls_id: str) -> tuple[int, int, int]:
        """North-south green, east-west green, and offset at one junction."""

        column, row = _column_and_row(tls_id)
        rows = math.isqrt(len(self.ns_greens_s))
        if column >= rows or row >= rows:
            raise ValueError(f"the plan has no junction {tls_id}")
        index = column * rows + row
        ns_green_s = self.ns_greens_s[index]
        return ns_green_s, self.cycle_s - ns_green_s - 2 * YELLOW_S, self.offsets_s[index]


def _column_and_row(tls_id: str) -> tuple[int, int]:
    if len(tls_id) < 2 or not tls_id[0].isalpha() or not tls_id[1:].isdigit():
        raise ValueError(f"unexpected traffic light id {tls_id}")
    column = ord(tls_id[0]) - ord("A")
    row = int(tls_id[1:])
    if column < 0 or row < 0:
        raise ValueError(f"unexpected traffic light id {tls_id}")
    return column, row


class FixedPlanController:
    """Play ``plan`` at every junction. A ``FixedPlan`` has one split for all of them."""

    name = ControllerName.FIXED_TUNED
    reads_pressure = False

    def __init__(self, plan: FixedPlan | GridPlan) -> None:
        self.plan = plan

    def initial_state(self, tls_id: str) -> SignalState:
        ns_green_s, ew_green_s, offset_s = self.plan.timing_for(tls_id)
        return state_at(offset_s, ns_green_s, ew_green_s)

    def request(
        self,
        time_s: int,
        tls_id: str,
        state: SignalState,
        pressure: Mapping[GreenPhase, int],
    ) -> GreenPhase:
        del state, pressure
        ns_green_s, ew_green_s, offset_s = self.plan.timing_for(tls_id)
        return scheduled_request(time_s + offset_s, ns_green_s, ew_green_s)


class SwitchingPlanController:
    """Play one fixed plan per stretch of the hour, switched by the clock.

    This controller is told when demand changes. ``advance`` still inserts
    yellow and min green, so a switch cannot show an illegal light.
    """

    name = ControllerName.FIXED_SWITCHING
    reads_pressure = False

    def __init__(self, plans: tuple[tuple[int, FixedPlan | GridPlan], ...]) -> None:
        starts = [start_s for start_s, _plan in plans]
        if not starts or starts[0] != 0 or starts != sorted(set(starts)):
            raise ValueError("plans must start at 0 and be in increasing time order")
        self._plans = tuple((start_s, FixedPlanController(plan)) for start_s, plan in plans)

    def initial_state(self, tls_id: str) -> SignalState:
        return self._plans[0][1].initial_state(tls_id)

    def request(
        self,
        time_s: int,
        tls_id: str,
        state: SignalState,
        pressure: Mapping[GreenPhase, int],
    ) -> GreenPhase:
        active = [plan for start_s, plan in self._plans if start_s <= time_s][-1]
        return active.request(time_s, tls_id, state, pressure)


class MaxPressureController:
    """Serve the green with strictly higher pressure. Ties keep the current green.

    Pressure is upstream queue minus downstream queue on the through movements
    (Varaiya, 2013). The same rule is the usual strong baseline in the
    traffic-signal RL papers (PressLight, MPLight, RESCO). Changing yellow
    keeps its destination. The machine still enforces min and max green.
    """

    name = ControllerName.MAX_PRESSURE
    reads_pressure = True

    def initial_state(self, tls_id: str) -> SignalState:
        del tls_id
        return Serving(GreenPhase.NS, 0)

    def request(
        self,
        time_s: int,
        tls_id: str,
        state: SignalState,
        pressure: Mapping[GreenPhase, int],
    ) -> GreenPhase:
        del time_s, tls_id
        if not isinstance(state, Serving):
            return state.destination
        return choose_phase(state.phase, pressure)


class RandomController:
    """Draw the next green from ``random.Random(seed)``.

    The draw happens every second. Min green still holds, so this cannot flash
    the light. It is a floor, not a proposal for a real controller.
    """

    name = ControllerName.RANDOM
    reads_pressure = False

    def __init__(self, seed: TrainSeed | EvalSeed) -> None:
        if type(seed) is not TrainSeed and type(seed) is not EvalSeed:
            raise TypeError("RandomController takes a TrainSeed or an EvalSeed")
        self._rng = random.Random(seed.value)

    def initial_state(self, tls_id: str) -> SignalState:
        del tls_id
        return Serving(GreenPhase.NS, 0)

    def request(
        self,
        time_s: int,
        tls_id: str,
        state: SignalState,
        pressure: Mapping[GreenPhase, int],
    ) -> GreenPhase:
        del time_s, tls_id, state, pressure
        return self._rng.choice((GreenPhase.NS, GreenPhase.EW))


def choose_phase(current: GreenPhase, pressure: Mapping[GreenPhase, int]) -> GreenPhase:
    """Argmax of pressure. The current phase wins a tie."""

    best = current
    best_value = pressure[current]
    for phase in (GreenPhase.NS, GreenPhase.EW):
        value = pressure[phase]
        if value > best_value:
            best = phase
            best_value = value
    return best
