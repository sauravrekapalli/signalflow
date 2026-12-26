# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Best fixed plan for one layout, traffic level and kind of driver: one cycle, and a split and an offset for every light.
Tuned on the traffic of seeds 0-19 on the fast copy of SUMO, cut into quarters of an hour so that bad ideas are dropped early.
    python plans.py main|traffic|today [effort] [workers] [match] [known.json]   writes plans-<set>.json, and skips what is already there
The search also starts from the plan in known.json, so it never ends with a worse one."""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from layouts import *
LO, HI, V, PART = 10, 60, 13.89, 825
class Search:
    cycles = (28, 30, 32, 34, 36, 38, 40, 42, 45, 48, 52, 56, 60, 66, 72, 80, 90, 100)
    def __init__(self, lay, demand, scale, drivers, seeds=20, seed=0, fair=0.):
        self.lay, self.drv, self.fair = lay, drivers, fair;   # fair: the same goal as in training, a second lost counts 1 + fair x (seconds this car has lost)
        self.hours = [departures(lay, demand, s, scale) for s in range(seeds)]; self.parts = [self.cut(h, k) for h in self.hours for k in range(4)]; self.n = len(self.parts); self.rng = np.random.default_rng(seed); self.used = 0.; r = lay.rates(demand, scale).max(0); ny, nx = lay.ny, lay.nx
        self.ew, self.ns = np.maximum(r[:ny], r[ny + 2 * nx:]), np.maximum(r[ny:ny + nx], r[ny + nx:ny + 2 * nx]); self.row = np.tile(np.arange(ny), nx); self.col = np.repeat(np.arange(nx), ny)   # light = column * ny + row
        self.groups = [np.array([j]) for j in range(lay.nj)] + [np.flatnonzero(self.row == r) for r in range(ny)] + [np.flatnonzero(self.col == c) for c in range(nx)] + [np.flatnonzero((self.row + self.col) % 2 == 1)]
        self.after = [np.flatnonzero(self.row >= r) for r in range(1, ny)] + [np.flatnonzero(self.col >= c) for c in range(1, nx)] + [np.flatnonzero((self.row == r) & (self.col >= c)) for r in range(ny) for c in range(1, nx)] + [np.flatnonzero((self.col == c) & (self.row >= r)) for c in range(nx) for r in range(1, ny)]
    @staticmethod
    def cut(h, k):   # the arrivals of one quarter
        nd, dep = np.zeros_like(h[0]), np.zeros((len(h[0]), 500), np.int32)
        for c, (n, d) in enumerate(zip(*h)): t = d[:n]; t = t[(t >= k * PART) & (t < (k + 1) * PART)] - k * PART; nd[c] = len(t); dep[c, :len(t)] = t
        return nd, dep
    def run(self, p, parts): self.used += len(parts) / 4; return np.array([self.goal(plan_hour(self.lay, *self.parts[s], [p], self.drv, horizon=PART + 75)) for s in parts])
    def full(self, p): self.used += len(self.hours); return float(np.mean([self.goal(plan_hour(self.lay, *h, [p], self.drv)) for h in self.hours]))
    def goal(self, r): return r[0] + self.fair / 2 * r[6]
    @staticmethod
    def ok(p): c, g, _ = p; h = c - 8 - g; return g.min() >= LO and h.min() >= LO and g.max() <= HI and h.max() <= HI
    def starts(self):
        """Every cycle with a few splits, and offsets that suit two-way waves (each neighbour in step or half a cycle apart), one-way waves (each neighbour one drive later, in either direction of each axis), or none."""
        out = []; dx, dy = self.lay.ew.mean(0)[1:-1], self.lay.ns.mean(0)[1:-1]; gaps = lambda d, c: np.concatenate([[0], np.cumsum([c // 2 if .25 <= (x / V / c) % 1 < .75 else 0 for x in d])]).astype(int); far = lambda d: np.concatenate([[0], np.cumsum(d) / V]); a, b = self.ns[self.col], self.ew[self.row]
        for c in self.cycles:
            seen = set()
            for share in (0., .5, 1.):   # from the shortest side green to greens in proportion to the traffic
                even = (c - 8) * a / (a + b); g = np.clip(np.round(share * even + (1 - share) * np.where(a <= b, LO, c - 8 - LO)), max(LO, c - 8 - HI), min(HI, c - 8 - LO)).astype(int)
                if share == 0. and np.allclose(a, b): g[:] = (c - 8) // 2
                if tuple(g) in seen or not self.ok((c, g, None)): continue
                seen.add(tuple(g)); out += [(c, g, (gaps(dx, c)[self.col] + gaps(dy, c)[self.row]) % c), (c, g, np.zeros(self.lay.nj, int))] + [(c, g, np.round(x * far(dx)[self.col] + y * far(dy)[self.row]).astype(int) % c) for x in (-1, 1) for y in (-1, 1)]
        return out
    def move(self, p):
        c, g, o = p; g, o = g.copy(), o.copy(); r = self.rng; kind = r.random(); d = int(r.choice([-1, 1]) * (r.integers(1, 4) if r.random() < .75 else r.integers(1, c // 2 + 1))); G = self.groups[r.integers(len(self.groups))]
        if kind < .30: o[G] += d
        elif kind < .55 and self.after: o[self.after[r.integers(len(self.after))]] += d
        elif kind < .88:
            d = int(r.choice([-2, -1, 1, 2])); G = G if r.random() < .8 else np.arange(len(g)); g[G] += d
            if r.random() < .7: o[G] += int(r.choice([d, d // 2]))
        else:
            d = int(r.choice([-3, -2, -1, 1, 2, 3])); o = np.round(o * (c + d) / c).astype(int); u = r.random(); g = g + (0 if u < .33 else d if u < .67 else d // 2); c += d
        return c, g, o % c
    def climb(self, p, q, budget):
        """Random moves, kept when better on all parts. A move is dropped as soon as it is behind on the parts seen so far."""
        end = self.used + budget
        while self.used < end:
            t = self.move(p)
            if not self.ok(t): continue
            x, k = np.zeros(0), 0
            for m in (*(m for m in (4, 8, 16, 32) if m < self.n), self.n):
                x = np.concatenate([x, self.run(t, range(k, m))]); k = m
                if x.mean() >= q[:k].mean(): break
            else: p, q = t, x
        return p, q
    def first(self):
        S = self.starts(); q = np.array([self.run(p, range(0, self.n, self.n // 2)[:2]).mean() for p in S]); top = np.argsort(q, kind="stable")[:max(12, len(S) // 4)]   # two quarters for all, four more for the best
        return sorted(((self.run(S[i], range(1, self.n, self.n // 4)[:4]).mean(), int(i), S[i]) for i in top), key=lambda x: x[:2])
    def best(self, effort=1., first=None, known=None):
        first = first or self.first(); top, seen = [], set()
        for _, _, p in first:
            if p[0] not in seen: seen.add(p[0]); top.append(p)
            if len(top) == 6: break
        B = effort * (1500 + 400 * self.lay.nj); top = [(p, self.run(p, range(self.n))) for p in top + ([known] if known else [])]
        for keep, share in ((3, .3), (2, .3), (2, .4)): top = sorted((self.climb(p, q, B * share / len(top)) for p, q in top), key=lambda x: x[1].mean())[:keep]
        return min(((p, self.full(p)) for p, _ in top), key=lambda x: x[1])
def job(a):
    (name, nx, ny, ew, ns), demand, scale, drivers, effort, known = a; lay = Layout(nx, ny, ew, ns, name); t = time.time(); s = Search(lay, demand, scale, drivers); (c, g, o), q = s.best(effort, known=known and (known[0], np.array(known[1]), np.array(known[2]))); o = (o - o[0]) % c; r = np.mean([plan_hour(lay, *departures(lay, demand, k, scale), [(c, g, o)], drivers) for k in range(100, 110)], 0)
    return key(lay, demand, scale, drivers), dict(plan=[int(c), g.tolist(), o.tolist()], tuned=q, fast=r.tolist(), hours=round(s.used), sec=round(time.time() - t))
if __name__ == "__main__":
    which = sys.argv[1]; effort = float(sys.argv[2]) if len(sys.argv) > 2 else 1.; W = int(sys.argv[3]) if len(sys.argv) > 3 else 4; match = sys.argv[4] if len(sys.argv) > 4 else ""; known = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}; f = f"plans-{which}.json"; done = json.load(open(f)) if os.path.exists(f) else {}
    jobs = [((l.name, l.nx, l.ny, l.ew, l.ns), d, s, dr, effort, known.get(key(l, d, s, dr), {}).get("plan")) for l, d, s, dr in settings(which) if match in key(l, d, s, dr) and d != "shifting" and key(l, d, s, dr) not in done]; jobs.sort(key=lambda j: -j[0][1] * j[0][2])
    with ProcessPoolExecutor(W) as pool:
        for k, r in pool.map(job, jobs):
            done[k] = r; json.dump(done, open(f + ".tmp", "w"), indent=0); os.replace(f + ".tmp", f); print(f"{k:50s} cycle {r['plan'][0]:3d}  seeds 0-19 {r['tuned']:.3f}  100-109 {r['fast'][0]:.3f} / {r['fast'][1]:.2f} left {r['fast'][4]:.1f}  {r['hours']} hours {r['sec']:.0f}s", flush=True)
