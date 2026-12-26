"""Phase strings and the green/yellow state machine.

``advance`` is the only way a request becomes the next second. It inserts
yellow and it refuses to leave a green before the minimum or stay past the
maximum. A caller cannot skip those rules by picking a different action.
"""

from __future__ import annotations

from signalflow.domain import (
    MAX_GREEN_S,
    MIN_GREEN_S,
    YELLOW_S,
    Changing,
    GreenPhase,
    Serving,
    SignalState,
)

# These four strings are the program netgenerate writes. The character order
# is SUMO's connection order on every junction: southbound, westbound,
# northbound, eastbound, and each approach is right, straight, left.
NS_GREEN = "GGgrrrGGgrrr"
NS_YELLOW = "yyyrrryyyrrr"
EW_GREEN = "rrrGGgrrrGGg"
EW_YELLOW = "rrryyyrrryyy"

_GREEN = {
    GreenPhase.NS: NS_GREEN,
    GreenPhase.EW: EW_GREEN,
}
_YELLOW = {
    GreenPhase.NS: NS_YELLOW,
    GreenPhase.EW: EW_YELLOW,
}


def other_phase(phase: GreenPhase) -> GreenPhase:
    if phase is GreenPhase.NS:
        return GreenPhase.EW
    if phase is GreenPhase.EW:
        return GreenPhase.NS
    raise AssertionError(phase)


def phase_string(state: SignalState) -> str:
    """The 12-character state to show while ``state`` is the current second."""

    if isinstance(state, Serving):
        return _GREEN[state.phase]
    if isinstance(state, Changing):
        return _YELLOW[state.origin]
    raise AssertionError(type(state))


def advance(
    state: SignalState, requested: GreenPhase, min_green_s: int = MIN_GREEN_S
) -> SignalState:
    """State for the next second, after ``state`` has been displayed once.

    A request for the other green is honored only after ``min_green_s``, which
    is the scenario's. At max green the other phase starts whether or not it was
    requested. Yellow runs for ``YELLOW_S`` seconds and ignores the request until
    it finishes.
    """

    if isinstance(state, Changing):
        if state.remaining_s > 1:
            return Changing(state.origin, state.destination, state.remaining_s - 1)
        return Serving(state.destination, 0)
    completed = state.elapsed_s + 1
    if requested is not state.phase and completed >= min_green_s:
        return Changing(state.phase, requested, YELLOW_S)
    if completed >= MAX_GREEN_S:
        return Changing(state.phase, other_phase(state.phase), YELLOW_S)
    return Serving(state.phase, completed)


def scheduled_request(time_s: int, ns_green_s: int, ew_green_s: int) -> GreenPhase:
    """Request that makes ``advance`` show ``ns_green_s`` then ``ew_green_s``.

    The switch is requested on the last green second. During yellow the
    machine ignores the request, so the value there only names the destination.
    Greens must already lie within the bounds. ``FixedPlan`` and ``GridPlan`` are
    what check that.
    """

    cycle = ns_green_s + ew_green_s + 2 * YELLOW_S
    local = time_s % cycle
    if local < ns_green_s:
        if local == ns_green_s - 1:
            return GreenPhase.EW
        return GreenPhase.NS
    if local < ns_green_s + YELLOW_S + ew_green_s:
        if local == ns_green_s + YELLOW_S + ew_green_s - 1:
            return GreenPhase.NS
        return GreenPhase.EW
    return GreenPhase.NS


def state_at(offset_s: int, ns_green_s: int, ew_green_s: int) -> SignalState:
    """Display state of a plan whose clock started ``offset_s`` seconds ago."""

    cycle = ns_green_s + ew_green_s + 2 * YELLOW_S
    shortest = min(ns_green_s, ew_green_s)
    state: SignalState = Serving(GreenPhase.NS, 0)
    for time_s in range(offset_s % cycle):
        state = advance(state, scheduled_request(time_s, ns_green_s, ew_green_s), shortest)
    return state


def follow_program(previous: SignalState | None, ryg: str) -> SignalState:
    """Recover a state from the string SUMO's own program is showing.

    Used when the runner is not driving the light. The string is the source
    of truth. Elapsed green counts up while the same green stays up.
    """

    if ryg == NS_GREEN:
        elapsed = 0
        if isinstance(previous, Serving) and previous.phase is GreenPhase.NS:
            elapsed = previous.elapsed_s + 1
        return Serving(GreenPhase.NS, elapsed)
    if ryg == EW_GREEN:
        elapsed = 0
        if isinstance(previous, Serving) and previous.phase is GreenPhase.EW:
            elapsed = previous.elapsed_s + 1
        return Serving(GreenPhase.EW, elapsed)
    if ryg == NS_YELLOW:
        remaining = YELLOW_S
        if isinstance(previous, Changing) and previous.origin is GreenPhase.NS:
            remaining = max(1, previous.remaining_s - 1)
        return Changing(GreenPhase.NS, GreenPhase.EW, remaining)
    if ryg == EW_YELLOW:
        remaining = YELLOW_S
        if isinstance(previous, Changing) and previous.origin is GreenPhase.EW:
            remaining = max(1, previous.remaining_s - 1)
        return Changing(GreenPhase.EW, GreenPhase.NS, remaining)
    raise RuntimeError(f"unexpected signal state {ryg}")


def schedule(
    ns_green_s: int,
    ew_green_s: int,
    offset_s: int,
    seconds: int,
) -> tuple[str, ...]:
    """Phase strings a fixed plan shows. Same functions the controller calls."""

    shortest = min(ns_green_s, ew_green_s)
    state: SignalState = state_at(offset_s, ns_green_s, ew_green_s)
    shown: list[str] = []
    for time_s in range(seconds):
        shown.append(phase_string(state))
        request = scheduled_request(time_s + offset_s, ns_green_s, ew_green_s)
        state = advance(state, request, shortest)
    return tuple(shown)


def min_green_open(state: SignalState, horizon_s: int = 1, min_green_s: int = MIN_GREEN_S) -> bool:
    """True when a request held for ``horizon_s`` seconds would leave this green.

    The state machine steps one second at a time, so the default horizon is
    one second. A controller holds one action for a whole decision. The
    switch can fall in the middle of that window. A one-second check says
    the switch is still illegal at the decision that actually ends a 10 s
    green, and the phase bit is then the only feature that differs from the
    start of the green by a large amount. Yellow already passed the minimum,
    so the flag stays true, and ``in_transition`` tells the agent the request
    waits until yellow ends.
    """

    if type(horizon_s) is not int or horizon_s < 1:
        raise ValueError("horizon_s must be a positive int")
    if isinstance(state, Changing):
        return True
    return state.elapsed_s + horizon_s >= min_green_s
