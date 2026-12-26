# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Python side of any.so: layouts, traffic, and environments that each have their own layout."""
import ctypes as C, os, random
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); lib = C.CDLL(os.path.join(D, os.environ.get("ANYLIB", "any.so")))
P, I, F = C.c_void_p, C.c_int, C.c_double
lib.geo_size.restype = lib.fs_size.restype = C.c_size_t; lib.geo_set.argtypes = [P, I, I, P, P]; lib.geo_get.argtypes = [P, P, P]
lib.fs_drivers.argtypes = [F, F]; lib.fs_fair.argtypes = [F]; lib.fs_reset.argtypes = [P, P, I, P, P, I, P, I]; lib.fs_step.argtypes = [P, P, I, P]; lib.fs_dump.argtypes = [P, I, P]; lib.fs_lights.argtypes = [P, P]; lib.fs_set_light.argtypes = [P, I, I, I, I]; lib.fs_score.argtypes = [P, P]; lib.fs_now.argtypes = [P]
lib.fs_clear.argtypes = [P, I]; lib.fs_put.argtypes = [P, I, I, F, F]; lib.fs_set_last.argtypes = [P, I, I, I]; lib.fs_set_flow.argtypes = [P, I, P]; lib.roll_view.argtypes = [I]; lib.view_all.argtypes = [P, P]; lib.answers.argtypes = [P, P, P]; lib.roll_drive.argtypes = [P, I]; lib.net5_set.argtypes = [I] * 3 + [P] * 7
lib.roll_fresh.argtypes = [P, I, F, F, I, I, P, I, P, I, P, P, P, F, F, F, P, P, P, P, I]; lib.roll_fresh.restype = I
lib.plan_hour.argtypes = [P, I, P, P, I, F, F, I, P, P, P, P, P]; lib.plan_start.argtypes = [P, I, P, P]; lib.plan_join.argtypes = [P, P]
MAXK, MAXJ, MAXC, MAXL, STRIDE = 5, 25, 20, 11, 1400
HOUR, END = 3600, 3300
RATE = {"balanced": (.08, .08), "rush_ew": (.20, .04), "rush_ns": (.04, .20)}   # cars per second on an east-west and on a north-south road
DEMANDS = ("balanced", "rush_ew", "shifting"); PERFECT, IMPERFECT = (0., 0.), (.5, .1)   # drivers: sigma, spread of the wanted speeds
def ptr(a): return a.ctypes.data
def periods(demand, end=END):
    if demand != "shifting": return [(0, end, demand)]
    a, b = end // 3, 2 * end // 3; return [(0, a, "rush_ew"), (a, b, "balanced"), (b, end, "rush_ns")]

class Layout:
    """nx columns and ny rows of lights. ew[row] are the street lengths of a row from west to east and ns[column] those of a column from south to
    north, light to light in metres, with the roads at the edge as first and last. One list instead of a list per row means the same for all rows."""
    def __init__(self, nx, ny, ew, ns, name=""):
        f = lambda x, n, k: np.round(np.broadcast_to(np.asarray(x, float), (n, k + 1)), 2).copy(order="C")
        self.nx, self.ny, self.ew, self.ns, self.name = nx, ny, f(ew, ny, nx), f(ns, nx, ny), name or f"{nx}x{ny}"
        self.nj, self.nc = nx * ny, 2 * (nx + ny); self.buf = C.create_string_buffer(lib.geo_size()); lib.geo_set(self.buf, nx, ny, ptr(self.ew), ptr(self.ns))
    def lanes(self):
        L, S = np.zeros((MAXC, MAXL)), np.zeros((MAXC, MAXK)); lib.geo_get(self.buf, ptr(L), ptr(S)); return L[:self.nc], S[:self.nc]
    def rates(self, demand, scale=1.):
        """Arrival rates per road for the three thirds of the hour. Roads: east, north, south, west."""
        p = [x[2] for x in periods(demand)]; p = p if len(p) == 3 else p * 3
        return np.array([[RATE[q][0] * scale] * self.ny + [RATE[q][1] * scale] * 2 * self.nx + [RATE[q][0] * scale] * self.ny for q in p], np.float32)
def grid(nx, ny, block): return Layout(nx, ny, block, block, f"{nx}x{ny} {block:g} m")

def departures(lay, demand, seed, scale=1.):
    """The repo's own draws for a seed (signalflow.scenarios.departures) on a grid of today's kind, and the same rule on any other."""
    rng = random.Random(seed); nd = np.zeros(lay.nc, np.int32); out = np.zeros((lay.nc, STRIDE), np.int32); c = 0
    for d, n in (("east", lay.ny), ("north", lay.nx), ("south", lay.nx), ("west", lay.ny)):
        for _ in range(n):
            t = [s for a, b, p in periods(demand) for pr in [RATE[p][0 if d in ("east", "west") else 1] * scale] for s in range(a, b) if rng.random() < pr]
            nd[c] = len(t); out[c, :len(t)] = t; c += 1
    return nd, out
def fast_departures(lay, rates, rng):
    """The same distribution, drawn with numpy. For training only. rates: thirds x roads"""
    pr = np.repeat(rates, END // 3, axis=0).T; hit = rng.random(pr.shape) < pr; nd = np.zeros(lay.nc, np.int32); out = np.zeros((lay.nc, STRIDE), np.int32)
    for c in range(lay.nc): t = np.flatnonzero(hit[c]); nd[c] = len(t); out[c, :len(t)] = t
    return nd, out

class Sims:
    """n independent simulations, each on its own layout."""
    def __init__(self, n):
        self.n = n; self.size = lib.fs_size(); self.buf = C.create_string_buffer(self.size * n); self.base = C.addressof(self.buf); self.lay = [None] * n; self.trip = [None] * n
    def at(self, i): return self.base + self.size * i
    def reset(self, i, lay, nd, dep, drivers=PERFECT, horizon=HOUR):
        lib.fs_drivers(*drivers); self.lay[i] = lay; self.trip[i] = np.zeros((int(nd.sum()) + 1, 3), np.float32); dep = np.ascontiguousarray(dep, np.int32); nd = np.ascontiguousarray(nd, np.int32)
        lib.fs_reset(self.at(i), lay.buf, horizon, ptr(nd), ptr(dep), dep.shape[1], ptr(self.trip[i]), len(self.trip[i]))
    def step(self, i, want, sec=1):
        r = np.zeros(self.lay[i].nj); w = np.ascontiguousarray(want, np.uint8); done = lib.fs_step(self.at(i), ptr(w), sec, ptr(r)); return r, bool(done)
    def time(self, i): return lib.fs_now(self.at(i))
    def lights(self, i): o = np.zeros((self.lay[i].nj, 3), np.int32); lib.fs_lights(self.at(i), ptr(o)); return o
    def cars(self, i, c): o = np.zeros((300, 4)); n = lib.fs_dump(self.at(i), c, ptr(o)); return o[:n]
    def view(self, i, dim): o = np.zeros((self.lay[i].nj, 4 * dim + 4), np.float32); lib.view_all(self.at(i), ptr(o)); return o
    def score(self, i):
        """Mean and p95 delay of all cars (time loss and waiting outside), mean and p95 time loss of the cars that finished, unfinished cars, cars, mean squared delay."""
        o = np.zeros(7); lib.fs_score(self.at(i), ptr(o)); return o
class Flow:
    """Cars per second that enter each street, averaged over about 3 minutes: what sim.c keeps itself, counted here from the positions of the cars in SUMO."""
    def __init__(self, lay): self.lay, self.lane, self.x = lay, {}, np.zeros((lay.nc, MAXK + 1))
    def second(self, cars):
        """cars: (name, road, lane) after every second. Even lanes are streets, odd ones cross a junction."""
        new, now = np.zeros_like(self.x), {}
        for i, c, l in cars:
            for m in range(self.lane.get(i, -1) + 1, l + 1): new[c, m // 2] += not m & 1
            now[i] = l
        self.lane = now; self.x += (new - self.x) / 180
    def push(self, e):
        for c in range(self.lay.nc): lib.fs_set_flow(e, c, ptr(self.x[c]))
def plan_hour(lay, nd, dep, plans, drivers=PERFECT, start=(0, 1100, 2200), horizon=HOUR):
    """plans: [(cycle, north-south green per light, offset per light)], one or one for each third of the hour. Same numbers as Sims.score."""
    a = [np.array(x, np.int32) for x in (start[:len(plans)], [p[0] for p in plans], [p[1] for p in plans], [p[2] for p in plans])]; o = np.zeros(7)
    lib.plan_hour(lay.buf, horizon, ptr(nd), ptr(dep), dep.shape[1], *drivers, len(plans), *(ptr(x) for x in a), ptr(o)); return o
