# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""A Layout as a SUMO network, with the project's drivers, lights and departures."""
import os, subprocess, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
from signalflow.sumo_home import binary, load_sumo_tools
load_sumo_tools()
import sumolib
from lib import *
NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW = "GGgrrrGGgrrr", "yyyrrryyyrrr", "rrrGGgrrrGGg", "rrryyyrrryyy"   # the order of links netgenerate and netconvert use, checked below
def names(lay): return [f"{chr(65 + c)}{r}" for c in range(lay.nx) for r in range(lay.ny)]
def roads(lay):
    """Edges of every road from entry to exit, in the order of the corridors in sim.c."""
    J = lambda c, r: f"left{r}" if c < 0 else f"right{r}" if c == lay.nx else f"bottom{c}" if r < 0 else f"top{c}" if r == lay.ny else f"{chr(65 + c)}{r}"
    east = [[J(c, r) for c in range(-1, lay.nx + 1)] for r in range(lay.ny)]; north = [[J(c, r) for r in range(-1, lay.ny + 1)] for c in range(lay.nx)]
    paths = east + north + [p[::-1] for p in north] + [p[::-1] for p in east]; return [[a + b for a, b in zip(p, p[1:])] for p in paths]
def write_net(lay, dest):
    """Same settings as the project's netgenerate call. Streets that do not fit a map of straight rows and columns get their length written into the edge."""
    dest = Path(dest); x = np.concatenate([[0], lay.ew[0].cumsum()]); y = np.concatenate([[0], lay.ns[0].cumsum()]); L, _ = lay.lanes(); node = {}
    for c in range(lay.nx):
        node[f"bottom{c}"], node[f"top{c}"] = (x[c + 1], 0), (x[c + 1], y[-1])
        for r in range(lay.ny): node[f"{chr(65 + c)}{r}"] = (x[c + 1], y[r + 1])
    for r in range(lay.ny): node[f"left{r}"], node[f"right{r}"] = (0, y[r + 1]), (x[-1], y[r + 1])
    lights = set(names(lay)); dest.with_suffix(".nod.xml").write_text("<nodes>\n" + "".join(f'<node id="{k}" x="{a:.2f}" y="{b:.2f}" type="{"traffic_light" if k in lights else "dead_end"}"/>\n' for k, (a, b) in node.items()) + "</nodes>\n")
    rows = []
    for c, edges in enumerate(roads(lay)):
        for i, e in enumerate(edges):
            k = next(k for k in node if e.startswith(k) and e[len(k):] in node); a, b = node[k], node[e[len(k):]]; plain = abs(a[0] - b[0]) + abs(a[1] - b[1]) - (7.2 if i in (0, len(edges) - 1) else 14.4)
            fixed = "" if abs(plain - L[c, 2 * i]) < .005 else f' length="{L[c, 2 * i]:.2f}"'; rows.append(f'<edge id="{e}" from="{k}" to="{e[len(k):]}" numLanes="1" speed="13.89" priority="-1"{fixed}/>\n')
    dest.with_suffix(".edg.xml").write_text("<edges>\n" + "".join(rows) + "</edges>\n")
    r = subprocess.run([binary("netconvert"), "-n", str(dest.with_suffix(".nod.xml")), "-e", str(dest.with_suffix(".edg.xml")), "--tls.green.time", "30", "--tls.yellow.time", "4", "--no-turnarounds", "true", "-o", str(dest)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dest
def lane_table(lay, net_path):
    """SUMO lane id -> (corridor, lane number), after checking every length and the link order at every light."""
    net = sumolib.net.readNet(str(net_path), withInternal=True, withPrograms=True); L, _ = lay.lanes(); at = {}
    for c, edges in enumerate(roads(lay)):
        lanes = [net.getEdge(e).getLanes() for e in edges]; assert all(len(x) == 1 for x in lanes); seq = []
        for a, b in zip(lanes, lanes[1:]):
            m = [k for k in a[0].getOutgoing() if k.getToLane() is b[0]]; assert len(m) == 1; seq += [a[0].getID(), m[0].getViaLaneID()]
        seq.append(lanes[-1][0].getID())
        for l, n in enumerate(seq): assert abs(net.getLane(n).getLength() - L[c, l]) < .0051, (n, net.getLane(n).getLength(), L[c, l]); assert abs(net.getLane(n).getSpeed() - 13.89) < 1e-9; at[n] = (c, l)
    for t in net.getTrafficLights(): p = [q for q in t.getPrograms().values()]; assert [q.state for q in p[0].getPhases()] == [NS_GREEN, NS_YELLOW, EW_GREEN, EW_YELLOW], t.getID()
    assert sorted(t.getID() for t in net.getTrafficLights()) == sorted(names(lay)); return at
def write_routes(lay, nd, dep, dest, drivers=PERFECT):
    side = ["east"] * lay.ny + ["north"] * lay.nx + ["south"] * lay.nx + ["west"] * lay.ny; R = roads(lay)
    cars = sorted((int(dep[c, i]), R[c][0], c, i) for c in range(lay.nc) for i in range(nd[c]))
    Path(dest).write_text('<routes>\n<vType id="car" accel="2.6" decel="4.5" sigma="%g" speedDev="%g" length="5" minGap="2.5" maxSpeed="13.89"/>\n' % drivers + "".join(f'<vehicle id="{side[c]}-{e}-{i}" type="car" depart="{t}" departLane="best" departSpeed="max"><route edges="{" ".join(R[c])}"/></vehicle>\n' for t, e, c, i in cars) + "</routes>\n")
    return {f"{side[c]}-{e}-{i}": (c, i) for t, e, c, i in cars}
def command(net, routes, trip, seed, horizon=HOUR):
    return [binary("sumo"), "-n", str(net), "-r", str(routes), "--begin", "0", "--end", str(horizon), "--seed", str(seed), "--time-to-teleport", "-1", "--no-step-log", "true", "--duration-log.disable", "true", "--tripinfo-output", str(trip), "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true"]
def read_trips(path, corridor_of=None):
    """Same six numbers as Sims.score, from SUMO's own trip file."""
    r = ET.parse(path).getroot().findall("tripinfo"); loss = np.array([float(t.get("timeLoss")) for t in r]); late = np.array([float(t.get("departDelay")) for t in r]); done = np.array([float(t.get("arrival")) >= 0 for t in r])
    p95 = lambda x: float(np.sort(x)[int(np.ceil(.95 * len(x))) - 1]) if len(x) else 0.; d = loss + late; f = loss[done]; return np.array([d.mean(), p95(d), f.mean() if len(f) else 0., p95(f), (~done).sum(), len(r)])
def show(L):   # what SUMO should show for (phase, elapsed, yellow)
    p, _, y = L; return (NS_YELLOW if y else NS_GREEN) if p == 0 else (EW_YELLOW if y else EW_GREEN)
