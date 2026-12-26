# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""The fixed test: twelve layouts and their traffic that no training run sees. Numbers are written to layouts.json once, so the test never changes.
Four even 3x3 grids on which the network trained on 200 m blocks fell behind, and eight drawn at random (2x2 to 4x4, half with uneven rows and columns, half with every street its own length)."""
import json, os
import numpy as np
from lib import *
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layouts.json")
def make():
    rng = np.random.default_rng(20261224); L = lambda *n: np.round(np.exp(rng.uniform(np.log(100), np.log(400), n))).astype(int).tolist(); out = [dict(name=f"3x3 {b} m", nx=3, ny=3, ew=[[b] * 4] * 3, ns=[[b] * 4] * 3) for b in (100, 150, 300, 400)]
    for i, (nx, ny) in enumerate([(2, 2), (3, 2), (2, 4), (3, 3), (3, 3), (4, 3), (4, 4), (4, 4)]):
        if i % 2 == 0: ew, ns, kind = [L(nx + 1)] * ny, [L(ny + 1)] * nx, "uneven"
        else: ew, ns, kind = L(ny, nx + 1), L(nx, ny + 1), "every street"
        out.append(dict(name=f"{nx}x{ny} {kind}", nx=nx, ny=ny, ew=ew, ns=ns))
    return out
def layouts(): return {d["name"]: Layout(d["nx"], d["ny"], d["ew"], d["ns"], d["name"]) for d in json.load(open(FILE))}
def settings(which="main"):
    """(layout, demand, scale, drivers). main: today's traffic on all twelve. traffic: other levels on four of them. today: the project's benchmark."""
    if which == "today": return [(grid(n, n, 200), d, 1., dr) for dr in (PERFECT, IMPERFECT) for n in (2, 3) for d in DEMANDS]
    T = layouts(); pick, scales = (list(T), (1.,)) if which == "main" else (["3x3 100 m", "3x3 400 m", "3x3 every street", "4x4 uneven"], (.6, 1.4)); return [(T[n], d, s, dr) for n in pick for s in scales for d in ("balanced", "rush_ew") for dr in (PERFECT, IMPERFECT)]
def key(lay, demand, scale, drivers): return f"{lay.name} | {demand} | x{scale:g} | {'perfect' if drivers == PERFECT else 'imperfect'}"
if __name__ == "__main__":
    assert not os.path.exists(FILE), "layouts.json is fixed"; json.dump(make(), open(FILE, "w"), indent=0)
    for n, l in layouts().items(): print(n, l.ew.astype(int).tolist(), l.ns.astype(int).tolist())
