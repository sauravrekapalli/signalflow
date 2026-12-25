# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Training settings in which a fixed plan may beat the network, each with a quick plan. train.py --library lets the plan lead the simulated futures there.
    python library.py OUT.json MINUTES SEED NET.pt [workers]     continues what OUT.json already has"""
import json, os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from plans import Search; from net import *; from settings import *
FAIR, HOURS = .05, 2
def setting(d, **k): return Setting(Layout(d["nx"], d["ny"], np.array(d["ew"]), np.array(d["ns"]), d["name"]), d["demand"], d["scale"], tuple(d["drivers"]), d["kind"], **k)
def hours(d, s): rng = np.random.default_rng(d["id"]); return [s.traffic(rng) for _ in range(HOURS)]   # the traffic on which plan and network are compared
def goal(r): return r[0] + FAIR / 2 * r[6]
def by_net(s, T):
    v = Sims(len(T)); r = []
    for i, x in enumerate(T): v.reset(i, s.lay, *x, s.drivers); lib.roll_drive(v.at(i), HOUR); r.append(goal(v.score(i)))
    return float(np.mean(r))
def by_plan(s, T, plan): n = s.lay.nj; p = (plan[0], np.array(plan[1:1 + n], np.int32), np.array(plan[1 + n:], np.int32)); return float(np.mean([goal(plan_hour(s.lay, *x, [p], s.drivers)) for x in T]))
def start(net): lib.fs_fair(FAIR); load(net).push()
def likely(rng):
    """Long streets, many lights and mostly perfect drivers: there a common rhythm of all lights pays most."""
    while True:
        nx, ny = (int(x) for x in rng.integers(2, 5, 2))
        if nx * ny > 5: break
    u = rng.random(); low = rng.choice([120, 220]); size = lambda n: rng.uniform(low, 430, n)
    if u < .5: b = round(float(rng.uniform(280, 430)), 1); l, kind = grid(nx, ny, b), "even"
    elif u < .8: l, kind = Layout(nx, ny, size(nx + 1), size(ny + 1), f"{nx}x{ny} uneven"), "uneven"
    else: l, kind = Layout(nx, ny, size((ny, nx + 1)), size((nx, ny + 1)), f"{nx}x{ny} every street"), "every street"
    return Setting(l, str(rng.choice(DEMANDS, p=[.4 if d == "balanced" else .5 if d == "rush_ew" else .1 for d in DEMANDS])), float(rng.uniform(.6, 1.5)), PERFECT if rng.random() < .85 else IMPERFECT, kind)
def job(a):
    i, seed = a; t = time.time(); s = likely(np.random.default_rng([77, seed, i])); l = s.lay
    d = dict(id=[78, seed, i], nx=l.nx, ny=l.ny, ew=np.asarray(l.ew).tolist(), ns=np.asarray(l.ns).tolist(), name=l.name, kind=s.kind, demand=s.demand, scale=s.scale, drivers=list(s.drivers), plan=None)
    T = hours(d, s); d["net"] = by_net(s, T); q = Search(l, s.demand, s.scale, s.drivers, seeds=6, fair=FAIR); q.cycles = (28, 32, 36, 42, 48, 56, 64, 74, 86, 100); first = q.first(); d["first"] = float(first[0][0])
    if d["first"] < 1.08 * d["net"]: (c, g, o), _ = q.best(.06, first); d["plan"] = [int(c), *g.tolist(), *o.tolist()]; d["by_plan"] = by_plan(s, T, d["plan"])
    d["sec"] = round(time.time() - t, 1); return d
if __name__ == "__main__":
    out, minutes, seed, net = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; W = int(sys.argv[5]) if len(sys.argv) > 5 else 4; done = json.load(open(out)) if os.path.exists(out) else []; have = {tuple(d["id"]) for d in done}; t = time.time()
    todo = (i for i in range(1 << 30) if (78, seed, i) not in have); say = lambda: print(f"{len(done)} settings, {sum(bool(d['plan']) for d in done)} with a plan, {sum(d['by_plan'] < d['net'] for d in done if d['plan'])} where it beats the network, {time.time() - t:.0f}s", flush=True)
    with ProcessPoolExecutor(W, initializer=start, initargs=(net,)) as pool:
        run = {pool.submit(job, (next(todo), seed)) for _ in range(W + 2)}
        while run:
            ready, run = wait(run, return_when=FIRST_COMPLETED); done += [f.result() for f in ready]
            if time.time() - t < 60 * minutes: run |= {pool.submit(job, (next(todo), seed)) for _ in ready}
            if len(done) % 20 == 0 or not run: json.dump(done, open(out + ".tmp", "w")); os.replace(out + ".tmp", out); say()
