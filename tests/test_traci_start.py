import socket
from pathlib import Path

from signalflow.domain import DemandName, EvalSeed, NetworkLayout
from signalflow.runner import _free_port, _traci_session, open_episode
from signalflow.scenarios import scenario

_SEED = EvalSeed(900_000_000)


def test_a_taken_port_still_starts_sumo(tmp_path: Path, monkeypatch) -> None:
    spec = scenario(NetworkLayout.SINGLE, DemandName.BALANCED, horizon_s=2, insert_end_s=1)
    _net, _trip, command = open_episode(spec, _SEED, tmp_path / "net")
    held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Bound, but not listening. SUMO cannot bind this port, and TraCI's connect
    # is refused instead of hanging on a socket that accepts and never speaks.
    held.bind(("127.0.0.1", 0))
    stolen = held.getsockname()[1]
    real = _free_port
    calls = {"n": 0}

    def first_port_is_taken() -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            return stolen
        return real()

    monkeypatch.setattr("signalflow.runner._free_port", first_port_is_taken)
    (tmp_path / "run").mkdir()
    try:
        with _traci_session(command, tmp_path / "run") as traci:
            assert float(traci.simulation.getTime()) == 0.0
    finally:
        held.close()
    assert calls["n"] >= 2
