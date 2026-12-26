# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Search for good fixed timings: plans.py GRID DEMAND DRIVERS MINUTES [--turns .1 .1] [--scale 1] [--out plans.json]. Every light has its own split, offset and, where it helps, greens for one road alone before or after the shared green."""
import argparse; from env import *
SLOT = [2, 0, 4, 3, 1, 5]   # order in a cycle: top road alone, both, bottom road alone, right road alone, both, left road alone. A part of 0 s is left out
class Plan:
    def __init__(s, d, ph, off): s.d, s.ph, s.off = np.array(d, np.int32), np.array(ph, np.uint8), np.array(off, np.int32); s.c = int(s.d[0].sum())
    def copy(s): return Plan(s.d, s.ph, s.off)
    def fine(s):
        c = s.d.sum(1)
        if (c != c[0]).any() or (s.d < 0).any() or not 28 <= c[0] <= 128: return False
        s.c = int(c[0]); return all((x[a] == 0 or x[a] >= 5) and (x[b] == 0 or x[b] >= 5) and (x[m] >= 14 or (x[m] == 0 and min(x[a], x[b]) >= 14)) and (x[m] == 0 or max(x[a], x[b]) + x[m] <= 64) and max(x[a], x[b], x[m]) <= 64 for x in s.d.tolist() for a, m, b in ((0, 1, 2), (3, 4, 5)))
    def data(s): return dict(greens=s.ph.tolist(), dur=s.d.tolist(), offset=[int(x) for x in s.off])
def drive(p): return lambda w: L.tl_plan(w.p, 3600, 6, ptr(p.ph), ptr(p.d), ptr(p.off))
def drive3(ps, at): return lambda w: [L.tl_plan(w.p, t, 6, ptr(p.ph), ptr(p.d), ptr(p.off)) for p, t in zip(ps, (*at, 3600))]
def quarter_turn(p, n):
    """the same plan for the grid turned by 90 degrees, so a plan for east-west rush serves north-south rush. Left turns stay left turns"""
    g = np.array([1, 0, 5, 2, 3, 4], np.uint8); q = p.copy()
    for c in range(n):
        for r in range(n): j, k = c * n + r, (n - 1 - r) * n + c; q.d[k], q.ph[k], q.off[k] = p.d[j], g[p.ph[j]], p.off[j]
    return q
def first(rng, nx, ny, rush):
    """the same timing at every light, with offsets that grow along rows and columns"""
    c = int(rng.integers(30, 110)); ns = int(c * (rng.uniform(.2, .45) if rush else rng.uniform(.4, .6))); d = [0, ns, 0, 0, c - ns, 0]; ph = list(SLOT)
    for k in (0, 2, 3, 5):
        if rng.random() < .35:
            b = 1 if k < 3 else 4; x = int(rng.integers(5, 16)); d[k] += x; d[b] -= x; o = 2 - k if k < 3 else 8 - k
            if rng.random() < .3: ph[k] = SLOT[o]
    a, b = rng.integers(0, c, 2); z = rng.integers(0, c) if rng.random() < .3 else 0; return Plan([d] * (nx * ny), [ph] * (nx * ny), [(a * i + b * j + z * ((i + j) % 2)) % c for i in range(nx) for j in range(ny)])
def move(p, rng, nx, ny):
    q = p.copy(); nj = nx * ny; u = rng.random(); js = list(range(nj)) if u < .3 else [int(rng.integers(nj))] if u < .7 else [i * ny + j for i in range(nx) for j in range(ny) if i == int(rng.integers(nx))] if u < .85 else [i * ny + j for j in [int(rng.integers(ny))] for i in range(nx)]; u = rng.random(); s = lambda n: int(rng.integers(1, n)) * (1 if rng.random() < .5 else -1)
    if not js: return q
    if u < .18:
        k = s(7); f = (p.c + k) / p.c
        for j in range(nj): b = 1 if rng.random() < q.d[j][:3].sum() / p.c else 4; q.d[j][b] += k
        if rng.random() < .6: q.off = np.round(q.off * f).astype(np.int32)
    elif u < .5:
        k = s(max(2, q.c // (2 if rng.random() < .3 else 8)))
        for j in js: q.off[j] = (q.off[j] + k) % q.c
    elif u < .8:
        a, b = (1, 4) if rng.random() < .5 else rng.choice(6, 2, replace=False); k = s(6)
        for j in js: q.d[j][a] += k; q.d[j][b] -= k
    else:
        x = int(rng.choice([0, 2, 3, 5])); b = 1 if x < 3 else 4
        for j in js:
            if q.d[j][x] and rng.random() < .5: q.d[j][b if rng.random() < .7 else 5 - b] += q.d[j][x]; q.d[j][x] = 0
            elif q.d[j][x] and rng.random() < .3: q.ph[j][x] = SLOT[x] if q.ph[j][x] != SLOT[x] else SLOT[2 - x if x < 3 else 8 - x]
            else: k = int(rng.integers(5, 16)) - q.d[j][x]; q.d[j][x] += k; q.d[j][b if rng.random() < .7 else 5 - b] -= k
    return q
def search(q, minutes, pool, seed=0, hours=16, n0=240, rush=True, log=print):
    rng = np.random.default_rng(seed); nx, ny = q.lay.nx, q.lay.ny; t0 = time.time(); f = lambda ps, hs, b=900: run_hours_many(pool, q, [drive(p) for p in ps], [b + h for h in hs])
    c = []
    while len(c) < n0: p = first(rng, nx, ny, rush); p.fine() and c.append(p)
    x = f(c, range(2)).mean(1); c = [c[i] for i in np.argsort(x)[:40]]; x = f(c, range(8)).mean(1); c = [c[i] for i in np.argsort(x)[:6]]; X = f(c, range(hours)); pop = list(zip(X, c)); tried = n0; log(f"start {min(x.mean() for x in X):.2f} {time.time() - t0:.0f}s", flush=True); bad = np.zeros(6, int); few = 4; batch = 8
    while time.time() - t0 < minutes * 60:
        left = 1 - (time.time() - t0) / (minutes * 60); keep = 6 if left > .75 else 3 if left > .4 else 1
        if len(pop) > keep: pop = sorted(pop, key=lambda z: z[0].mean())[:keep]
        ks = rng.integers(len(pop), size=batch); cand = []
        for k in ks:
            while True:
                p = move(pop[k][1], rng, nx, ny)
                if rng.random() < .35: p = move(p, rng, nx, ny)
                if p.fine(): cand.append(p); break
        order = rng.permutation(hours); a = f(cand, order[:few]); tried += batch; ok = [i for i in range(batch) if a[i].mean() < pop[ks[i]][0][order[:few]].mean() * 1.01]
        if ok:
            b = f([cand[i] for i in ok], order[few:])
            for i, y in zip(ok, b):
                z = np.empty(hours); z[order[:few]] = a[i]; z[order[few:]] = y
                if z.mean() < pop[ks[i]][0].mean(): pop[ks[i]] = (z, cand[i])
    y = f([p for _, p in pop], range(32), 5000).mean(1); k = int(np.argmin(y)); log(f"tuned {pop[k][0].mean():.2f}, other hours {y[k]:.2f}, {tried} plans, {time.time() - t0:.0f}s", flush=True); return pop[k][1], float(y[k])
def run_hours_many(pool, q, runs, seeds):
    """mean delay for every run on every seed"""
    tl = threading.local()
    def one(a):
        if not hasattr(tl, "w"): tl.w = World()
        tl.w.random(q, a[1] * 1_000_003); a[0](tl.w); return float(tl.w.result()[0].mean())
    return np.array(list(pool.map(one, [(r, s) for r in runs for s in seeds]))).reshape(len(runs), len(seeds))
if __name__ == "__main__":
    p = argparse.ArgumentParser(); a = p.add_argument; a("grid", type=int); a("demand"); a("drivers", choices=["perfect", "imperfect"]); a("minutes", type=float); a("--turns", type=float, nargs=2, default=[.1, .1]); a("--scale", type=float, default=1.); a("--out", default="runs/plans.json"); a("--seed", type=int, default=0); a("--threads", type=int, default=4); c = p.parse_args(); n = c.grid; pool = ThreadPoolExecutor(c.threads); dr = PERFECT if c.drivers == "perfect" else IMPERFECT; key = lambda d: f"{grid(n, n).name} {d} {c.drivers}"; old = json.load(open(c.out)) if os.path.exists(c.out) else {}; q = today(n, c.demand, dr, *c.turns, c.scale); back = lambda x: Plan(x["dur"], x["greens"], x["offset"])
    if c.demand == "shifting":   # the plans for rush, balanced and rush turned by 90 degrees, with the best moments to change
        A, B = back(old[key("rush_ew")]), back(old[key("balanced")]); ps = [A, B, quarter_turn(A, n)]; T = [(s, t) for s in range(1000, 1500, 50) for t in range(2100, 2600, 50)]; x = run_hours_many(pool, q, [drive3(ps, t) for t in T], range(900, 908)).mean(1); T = [T[i] for i in np.argsort(x)[:8]]; x = run_hours_many(pool, q, [drive3(ps, t) for t in T], range(5000, 5032)).mean(1); at = T[int(np.argmin(x))]; new = dict(parts=[p.data() for p in ps], at=at); run = drive3(ps, at)
    else: b, _ = search(q, c.minutes, pool, c.seed, rush=c.demand != "balanced"); new = b.data(); run = drive(b)
    r = run_hours(pool, [(q, (70_000 + i) * 1_000_003 + DEMANDS.index(c.demand)) for i in range(16)], run); new["score"] = [float(r[:, 0].mean()), float(r[:, 1].mean()), int(r[:, 2].sum()), int(r[:, 3].sum())]; old = json.load(open(c.out)) if os.path.exists(c.out) else {}
    if key(c.demand) not in old or old[key(c.demand)]["score"][0] > new["score"][0]: old[key(c.demand)] = new; json.dump(old, open(c.out, "w"))
    print(f"{key(c.demand)} x{c.scale:g}: mean {new['score'][0]:.2f} p95 {new['score'][1]:.1f} left {new['score'][2]}/{new['score'][3]} | {json.dumps(new)}", flush=True)
