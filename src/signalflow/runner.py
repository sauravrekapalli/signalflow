"""Run a headless SUMO episode through TraCI and score it from tripinfo."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import socket
import subprocess
import tempfile
from pathlib import Path

from signalflow.domain import (
    ControllerName,
    DelayMetrics,
    Direction,
    EpisodeResult,
    EvalSeed,
    IncompleteEpisode,
    NetworkLayout,
    NetworkReport,
    PhaseSpec,
    Scenario,
    SignalObservation,
    SignalProgram,
    TrainSeed,
    Trip,
)
from signalflow.metrics import parse_tripinfo, summarize
from signalflow.scenarios import (
    build_network,
    corridors,
    probability,
    road_lane_count,
    write_routes,
)
from signalflow.sumo_home import binary, load_sumo_tools

# A phase of duration D is still reported at simulation time D. The next step
# applies the change, so the following phase is first visible at time D + 1.
PHASE_SAMPLE_TIMES_S = (0, 30, 31, 35)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class SumoFailed(RuntimeError):
    """SUMO exited with an error or wrote a warning."""


def inspect_network(layout: NetworkLayout, work_dir: Path) -> NetworkReport:
    work_dir.mkdir(parents=True, exist_ok=True)
    net_path = build_network(layout, work_dir / "net.xml")
    routes_path = work_dir / "routes.rou.xml"
    routes_path.write_text("<routes/>\n")
    lane_count = road_lane_count(net_path)
    programs: list[SignalProgram] = []
    observations: list[SignalObservation] = []
    with _traci_session(
        _base_command(net_path, routes_path, horizon_s=36, seed=0), work_dir
    ) as traci:
        tls_ids = tuple(sorted(traci.trafficlight.getIDList()))
        for tls_id in tls_ids:
            logic = traci.trafficlight.getAllProgramLogics(tls_id)[0]
            programs.append(
                SignalProgram(
                    tls_id=tls_id,
                    phases=tuple(
                        PhaseSpec(duration_s=phase.duration, state=phase.state)
                        for phase in logic.phases
                    ),
                    controlled_lanes=tuple(traci.trafficlight.getControlledLanes(tls_id)),
                )
            )
        sample_at = set(PHASE_SAMPLE_TIMES_S)
        while True:
            time_s = float(traci.simulation.getTime())
            if time_s in sample_at:
                for tls_id in tls_ids:
                    observations.append(
                        SignalObservation(
                            tls_id=tls_id,
                            time_s=time_s,
                            state=traci.trafficlight.getRedYellowGreenState(tls_id),
                        )
                    )
            if time_s >= PHASE_SAMPLE_TIMES_S[-1]:
                break
            traci.simulationStep()
    return NetworkReport(
        layout=layout,
        lane_count=lane_count,
        signals=tuple(programs),
        observations=tuple(observations),
    )


def open_episode(
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
    work_dir: Path,
) -> tuple[Path, Path, list[str]]:
    """Write the network and routes and return the SUMO command.

    The second path is tripinfo. The static runner and the controlled runner
    both start here, so a difference in delay is the signal, not the demand.
    """

    work_dir.mkdir(parents=True, exist_ok=True)
    net_path = build_network(scenario.layout, work_dir / "net.xml")
    routes_path = work_dir / "routes.rou.xml"
    write_routes(
        corridors(net_path),
        scenario.demand,
        seed,
        scenario.insert_end_s,
        routes_path,
    )
    tripinfo_path = work_dir / "tripinfo.xml"
    command = _base_command(
        net_path,
        routes_path,
        horizon_s=scenario.horizon_s,
        seed=seed.value,
    )
    command.extend(
        [
            "--tripinfo-output",
            str(tripinfo_path),
            "--tripinfo-output.write-unfinished",
            "true",
        ]
    )
    return net_path, tripinfo_path, command


def run_episode(
    scenario: Scenario,
    seed: TrainSeed | EvalSeed,
    work_dir: Path,
) -> tuple[Trip, ...]:
    """Step SUMO without touching the signal. The network's program runs."""

    _net_path, tripinfo_path, command = open_episode(scenario, seed, work_dir)
    with _traci_session(command, work_dir) as traci:
        while float(traci.simulation.getTime()) < scenario.horizon_s:
            traci.simulationStep()
    if not tripinfo_path.is_file():
        raise SumoFailed("SUMO did not write tripinfo")
    return parse_tripinfo(tripinfo_path)


def evaluate_fixed_time(scenario: Scenario, seed: EvalSeed, work_dir: Path) -> EpisodeResult:
    """Score the static signal program. Refuses a training seed before SUMO starts."""

    if type(seed) is not EvalSeed:
        raise TypeError("evaluation takes an EvalSeed")
    trips = run_episode(scenario, seed, work_dir)
    metrics = summarize(trips)
    if not metrics.complete or metrics.mean_time_loss_s is None or metrics.p95_time_loss_s is None:
        raise IncompleteEpisode(_incomplete_message(metrics))
    return EpisodeResult(
        controller=ControllerName.FIXED_TIME,
        scenario=scenario,
        seed=seed,
        mean_time_loss_s=metrics.mean_time_loss_s,
        p95_time_loss_s=metrics.p95_time_loss_s,
        throughput=metrics.throughput,
        unfinished=metrics.unfinished,
        teleports=metrics.teleports,
        removed=metrics.removed,
        config_hash=config_hash(scenario, seed),
        git_commit=git_commit(),
    )


def config_hash(scenario: Scenario, seed: EvalSeed) -> str:
    payload = {
        "controller": ControllerName.FIXED_TIME.value,
        "demand": scenario.demand.value,
        "horizon_s": scenario.horizon_s,
        "insert_end_s": scenario.insert_end_s,
        "layout": scenario.layout.value,
        "rates": [
            {"direction": direction.value, "probability": probability(scenario.demand, direction)}
            for direction in Direction
        ],
        "seed": seed.value,
        "sumo": sumo_version(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def sumo_version() -> str:
    load_sumo_tools()
    completed = subprocess.run(
        [binary("sumo"), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in completed.stdout.splitlines():
        marker = "SUMO sumo "
        if marker in line:
            return line.split(marker, 1)[1].split()[0]
    raise RuntimeError(completed.stdout or completed.stderr or "could not read SUMO version")


def git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _base_command(net_path: Path, routes_path: Path, *, horizon_s: int, seed: int) -> list[str]:
    return [
        binary("sumo"),
        "-n",
        str(net_path),
        "-r",
        str(routes_path),
        "--begin",
        "0",
        "--end",
        str(horizon_s),
        "--seed",
        str(seed),
        "--time-to-teleport",
        "-1",
        "--no-step-log",
        "true",
        "--duration-log.disable",
        "true",
        "--start",
    ]


def _incomplete_message(metrics: DelayMetrics) -> str:
    return (
        "episode is not complete: "
        f"throughput={metrics.throughput} unfinished={metrics.unfinished} "
        f"teleports={metrics.teleports} removed={metrics.removed}"
    )


# One launch holds this from the port probe until that SUMO accepts the
# client. The probe socket is closed before SUMO binds, so two launches can
# otherwise be handed the same port. SUMO then exits with "Address already
# in use" and the client used to retry that dead port for 31 seconds.
_PORT_LOCK = Path(tempfile.gettempdir()) / "signalflow-traci.lock"
_PORT_ATTEMPTS = 4
_CONNECT_RETRIES = 30


class _TraCISession:
    def __init__(self, command: list[str], work_dir: Path) -> None:
        load_sumo_tools()
        import traci

        self._traci = traci
        self._stderr_path = work_dir / "sumo.stderr"
        self._stdout_path = work_dir / "sumo.stdout"
        self._stderr_file = self._stderr_path.open("w")
        self._stdout_file = self._stdout_path.open("w")
        self._process: subprocess.Popen[bytes] | None = None
        self._connected = False
        last: BaseException | None = None
        for _attempt in range(_PORT_ATTEMPTS):
            self._rewind_logs()
            try:
                self._start(command)
                return
            except Exception as exc:
                last = exc
                self._drop_connection()
                self._wait(kill=True)
        self._close_logs()
        assert last is not None
        raise self._with_stderr(last)

    def __enter__(self):
        return self._traci

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if self._connected:
                self._traci.close()
            self._wait(kill=False)
        finally:
            self._close_logs()
        if exc_type is not None:
            return
        stderr = self._stderr_path.read_text().strip()
        process = self._process
        if process is None or process.returncode != 0:
            code = None if process is None else process.returncode
            raise SumoFailed(stderr or f"SUMO exit {code}")
        if stderr:
            raise SumoFailed(stderr)

    def _start(self, command: list[str]) -> None:
        with _port_lock():
            port = _free_port()
            self._process = subprocess.Popen(
                [*command, "--remote-port", str(port)],
                stdout=self._stdout_file,
                stderr=self._stderr_file,
            )
            # TraCI prints "Retrying in 1 seconds" while SUMO binds the port.
            # Passing the process makes a dead SUMO fail on the first try
            # instead of waiting out the retries on a port nothing listens on.
            with contextlib.redirect_stdout(self._stdout_file):
                self._traci.init(port, numRetries=_CONNECT_RETRIES, proc=self._process)
        self._connected = True

    def _drop_connection(self) -> None:
        try:
            self._traci.close()
        except Exception:
            return

    def _rewind_logs(self) -> None:
        for handle in (self._stdout_file, self._stderr_file):
            handle.seek(0)
            handle.truncate()

    def _with_stderr(self, error: BaseException) -> BaseException:
        text = self._stderr_path.read_text().strip()
        if not text:
            return error
        return type(error)(f"{error}\n{text}")

    def _wait(self, *, kill: bool) -> None:
        process = self._process
        if process is None:
            return
        if kill and process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=30)

    def _close_logs(self) -> None:
        self._stdout_file.close()
        self._stderr_file.close()


@contextlib.contextmanager
def _port_lock():
    with _PORT_LOCK.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _traci_session(command: list[str], work_dir: Path) -> _TraCISession:
    return _TraCISession(command, work_dir)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
