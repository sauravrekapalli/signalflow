# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""What the network trains and is tested on: random layouts, traffic and drivers."""
from dataclasses import dataclass
from lib import *
@dataclass
class Setting:
    lay: Layout; demand: str; scale: float; drivers: tuple; kind: str = ""; plan: object = None; lead: int = 0   # plan: cycle, north-south greens and offsets of a fixed plan that drives the simulated futures. lead 1: it also drives up to the decision
    def __post_init__(self):
        L, S = self.lay.lanes(); K = [self.lay.nx] * self.lay.ny + [self.lay.ny] * 2 * self.lay.nx + [self.lay.nx] * self.lay.ny
        cross = float(np.mean([S[c, k - 1] - S[c, 0] for c, k in enumerate(K)])) / 13.89; self.H = int(min(150, max(60, 30 + 2.1 * cross)))   # seconds a comparison looks ahead: 60 on today's 2x2, 90 on today's 3x3
        self.rates = self.lay.rates(self.demand, self.scale); free = float(np.mean(L.sum(1))) / 13.89; self.cars = float(self.rates.mean(0).sum()) * (free + 15)   # cars on the road, roughly
        self.block = float(np.mean([*self.lay.ew.ravel(), *self.lay.ns.ravel()]))
    def traffic(self, rng): return fast_departures(self.lay, self.rates, rng)
def length(rng, n=None): return np.exp(rng.uniform(np.log(100), np.log(400), n))   # 100 to 400 m, half of them below 200 m
def random_layout(rng, today=.15):
    u = rng.random()
    if u < today: n = int(rng.integers(2, 4)); return grid(n, n, 200), "today"
    nx, ny = (int(x) for x in rng.integers(2, 5, 2)); u = rng.random()
    if u < .3: b = round(float(length(rng)), 1); return grid(nx, ny, b), "even"
    if u < .7: return Layout(nx, ny, length(rng, nx + 1), length(rng, ny + 1), f"{nx}x{ny} uneven"), "uneven"   # straight rows and columns, each gap its own
    return Layout(nx, ny, length(rng, (ny, nx + 1)), length(rng, (nx, ny + 1)), f"{nx}x{ny} every street"), "every street"
def random_setting(rng, today=.15, lo=.5, hi=1.5):
    lay, kind = random_layout(rng, today); demand = DEMANDS[rng.integers(3)]; scale = 1. if kind == "today" and rng.random() < .5 else float(rng.uniform(lo, hi))
    return Setting(lay, demand, scale, IMPERFECT if rng.random() < .5 else PERFECT, kind)
