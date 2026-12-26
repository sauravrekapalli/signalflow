# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""A Layout as a SUMO network, and hours of traffic for SUMO."""
import subprocess; from pathlib import Path; from env import *; from signalflow.sumo_home import binary
def write_net(lay, dest):
    """Same junctions as the project's netgenerate call. Streets that do not fit straight rows and columns get their length written into the edge."""
    dest = Path(dest); x = np.concatenate([[0], np.cumsum(lay.ew[0])]); y = np.concatenate([[0], np.cumsum(lay.ns[0])]); node = {}; J = lambda c, w: f"left{w}" if c < 0 else f"right{w}" if c == lay.nx else f"bottom{c}" if w < 0 else f"top{c}" if w == lay.ny else f"{chr(65 + c)}{w}"
    for c in range(-1, lay.nx + 1):
        for w in range(-1, lay.ny + 1):
            if (c in (-1, lay.nx)) + (w in (-1, lay.ny)) < 2: node[J(c, w)] = (x[c + 1], y[w + 1], "traffic_light" if 0 <= c < lay.nx and 0 <= w < lay.ny else "dead_end")
    segs = [(J(i - 1, w), J(i, w), lay.ew[w][i], i in (0, lay.nx)) for w in range(lay.ny) for i in range(lay.nx + 1)] + [(J(c, i - 1), J(c, i), lay.ns[c][i], i in (0, lay.ny)) for c in range(lay.nx) for i in range(lay.ny + 1)]
    dest.with_suffix(".nod.xml").write_text("<nodes>\n" + "".join(f'<node id="{k}" x="{a:.4f}" y="{b:.4f}" type="{t}"/>\n' for k, (a, b, t) in node.items()) + "</nodes>\n")
    dest.with_suffix(".edg.xml").write_text("<edges>\n" + "".join(f'<edge id="{p + q}" from="{p}" to="{q}" numLanes="1" speed="13.89" priority="-1" length="{b - (7.2 if e else 14.4):.6f}"/>\n' for a, c, b, e in segs for p, q in ((a, c), (c, a))) + "</edges>\n")
    r = subprocess.run([binary("netconvert"), "-n", str(dest.with_suffix(".nod.xml")), "-e", str(dest.with_suffix(".edg.xml")), "--tls.green.time", "30", "--tls.yellow.time", "4", "--no-turnarounds", "true", "--precision", "6", "-o", str(dest)], capture_output=True, text=True); assert r.returncode == 0, r.stderr
    return dest
def round_(lay): return Layout(lay.nx, lay.ny, np.round(lay.ew, 1), np.round(lay.ns, 1), lay.name)
def hour(q, seed, end=3300):
    """the traffic of a Setting as [(id, depart, edges, speed factor)] in order of departure"""
    import random; b = base(q.lay.nx, q.lay.ny); rng = random.Random(seed); fr = random.Random(seed * 104729 + 7); out = []; R = b.rec[0]; inv = {int(l): 4 * j + a for j, row in enumerate(R["road"][:q.lay.nx * q.lay.ny]) for a, l in enumerate(row)}
    for r, e in enumerate(b.entries):
        n = 0
        for t in range(end):
            if rng.random() >= q.rate[0 if t < end // 3 else 1 if t < 2 * end // 3 else 2][r]: continue
            l = b.L[e]; path = [e[:-2]]
            while R["nout"][l]: s = q.share[2 * inv[l]:2 * inv[l] + 2]; u = rng.random(); m = 2 if u < s[0] else 0 if u < s[0] + s[1] else 1; l = int(R["link"][R["out"][l][m]]["to"]); path.append(b.lanes[l][:-2])
            out.append((f"{e[:-2]}-{n}", t, tuple(path), min(max(fr.gauss(1, q.drivers[1]), .2), 2.) if q.drivers[1] else 1.)); n += 1
    return sorted(out, key=lambda c: (c[1], c[0]))
