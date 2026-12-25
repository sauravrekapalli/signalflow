# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Networks with any street lengths, hours of traffic with turning cars, the policy network in torch and in C, and scoring."""
import ctypes as C, json, math, os, sys, threading, time, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from torch import nn
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ.setdefault("TS_LIB", os.path.join(HERE, "libtl.so")); sys.path.insert(0, HERE); import ts
L = C.CDLL(os.path.join(HERE, os.environ.get("TL_LIB", "libtl.so"))); P, I, D = C.c_void_p, C.c_int, C.c_double
L.tl_size.restype = C.c_size_t; L.tl_free.argtypes = [P]
L.tl_random_hour.argtypes = [P, I, I, I, D, D, P, I, P, P]; L.tl_given_hour.argtypes = [P, I, I, I, D, P, P]
L.tl_result.argtypes = [P, P]; L.tl_drive.argtypes = [P, I]; L.tl_plan.argtypes = [P, I, I, P, P, P]; L.tl_rule.argtypes = [P, I, P]; L.tl_rule_want.argtypes = [P, P, P]; L.tl_share.argtypes = [P, P]; L.tl_time.argtypes = [P]; L.tl_light.argtypes = [P, I, P]; L.tl_observe.argtypes = [P, I, P]; L.tl_step.argtypes = [P, P, P]; L.tl_sig.argtypes = [P, P]; L.tl_want.argtypes = [P, P]
L.tl_roll.argtypes = [P, D, D, P, I] + [P] * 10; L.tl_gae.argtypes = [I, P, P, P, P, P, D, D, P, P]; L.tl_scratch.argtypes = [P]; L.tl_slow.argtypes = [D]; L.tl_ahead.argtypes = [P, P, P, I, P, P, P]; L.tl_ahead_want.argtypes = [P, P, P, P, P, P, P]; L.tl_rebuild.argtypes = [P, D, I, P, P, P, P]; L.tl_view.argtypes = [P] * 10; L.tl_cost.argtypes = [P, I]; L.tl_cost.restype = D; L.tl_fresh.argtypes = [P, P, I, P, I, D, I, P]; L.tl_same_lights.argtypes = [P, P]
L.tl_compare.argtypes = [P, P, P, I, D, D, D, D, I, P, I, D, P, I, P, P, P, P]; L.tl_probe.argtypes = [P, P, P, I, D, D, D, I, I, P, P, I, D, P, I, P, P, P, P, P]; L.tl_load.argtypes = [P, I, I, I, I, P, P, P, P, P]; L.tl_request.argtypes = [P, P]; L.tl_dark.argtypes = [P]
L.an_set.argtypes = [I, I, I, I] + [P] * 10 + [D]; L.an_logits.argtypes = [P, I, P]
NC, FA = 29, 265; FT, OBS = FA + 2 * NC, 4 * FA; GREENS = [5, 10, 1, 2, 4, 8]
RATE = {"balanced": (.08, .08), "rush_ew": (.20, .04), "rush_ns": (.04, .20)}; DEMANDS = ("balanced", "rush_ew", "shifting"); PERFECT, IMPERFECT = (0., 0.), (.5, .1)
ptr = lambda a: a.ctypes.data
BASE = {}
def base(nx, ny):
    if (nx, ny) not in BASE: BASE[nx, ny] = ts.Net(os.path.join(HERE, f"nets/{nx}x{ny}.dump"))
    return BASE[nx, ny]
@dataclass
class Layout:
    """nx x ny lights. ew[row][i]: street lengths from the left edge to the right one, ns[column][i]: from the bottom to the top, light to light in metres"""
    nx: int; ny: int; ew: np.ndarray; ns: np.ndarray; name: str = ""
    def rec(s):
        """the network in the C layout, with these lengths"""
        b = base(s.nx, s.ny); r = b.rec.copy(); J = lambda c, w: f"left{w}" if c < 0 else f"right{w}" if c == s.nx else f"bottom{c}" if w < 0 else f"top{c}" if w == s.ny else f"{chr(65 + c)}{w}"
        for w in range(s.ny):
            for i in range(s.nx + 1):
                for e in (J(i - 1, w) + J(i, w), J(i, w) + J(i - 1, w)): r[0]["len"][b.L[e + "_0"]] = s.ew[w][i] - (7.2 if i in (0, s.nx) else 14.4)
        for c in range(s.nx):
            for i in range(s.ny + 1):
                for e in (J(c, i - 1) + J(c, i), J(c, i) + J(c, i - 1)): r[0]["len"][b.L[e + "_0"]] = s.ns[c][i] - (7.2 if i in (0, s.ny) else 14.4)
        return r
def grid(nx, ny, b=200.): return Layout(nx, ny, np.full((ny, nx + 1), b), np.full((nx, ny + 1), b), f"{nx}x{ny} {b:g} m")
def rates(nx, ny, demand, scale=1.):
    p = ["rush_ew", "balanced", "rush_ns"] if demand == "shifting" else [demand] * 3
    return np.array([[RATE[q][0 if e.startswith(("left", "right")) else 1] * scale for e in base(nx, ny).entries] for q in p], np.float32)
def shares(nx, ny, pl, pr): return np.tile(np.array([pl, pr], np.float32), 4 * nx * ny)
class Look(C.Structure):   # how the lookahead works, see tl.c
    _fields_ = [("margin", D), ("sure", D), ("K", I), ("H", I), ("hide", I), ("end", I), ("spread", D), ("rate", P), ("turns", I), ("wait1", I), ("wait2", I)]
@dataclass
class Setting:
    lay: Layout; rate: np.ndarray; share: np.ndarray; drivers: tuple; name: str = ""
def today(n, demand, drivers=PERFECT, pl=.1, pr=.1, scale=1.): return Setting(grid(n, n), rates(n, n, demand, scale), shares(n, n, pl, pr), drivers, f"{n}x{n} {demand}")
def length(rng, n=None): return np.exp(rng.uniform(np.log(100), np.log(400), n))   # 100 to 400 m, half of them below 200 m
def random_setting(rng, project=.35, straight=.2, sizes=(2, 5)):
    """Half known, half new: the project's grids or random streets, its demand or a random one, 10% turns or any share, perfect or imperfect drivers"""
    if rng.random() < project: n = int(rng.integers(2, 4)); lay = grid(n, n)
    else:
        nx, ny = (int(x) for x in rng.integers(*sizes, 2)); u = rng.random()
        lay = grid(nx, ny, float(length(rng))) if u < .3 else Layout(nx, ny, np.tile(length(rng, nx + 1), (ny, 1)), np.tile(length(rng, ny + 1), (nx, 1)), "uneven") if u < .7 else Layout(nx, ny, length(rng, (ny, nx + 1)), length(rng, (nx, ny + 1)), "every street")
    nx, ny = lay.nx, lay.ny; u = rng.random()
    if u < straight: sh = shares(nx, ny, 0., 0.)
    elif u < straight + (1 - straight) / 2: sh = shares(nx, ny, .1, .1)
    else: sh = shares(nx, ny, rng.uniform(0, .2), rng.uniform(0, .2)) * rng.uniform(.5, 1.5, 8 * nx * ny).astype(np.float32)
    if rng.random() < .6: d = DEMANDS[rng.integers(3)]; r = rates(nx, ny, d, 1. if rng.random() < .5 else rng.uniform(.5, 1.25)); nm = d
    else:
        ew = np.array([e.startswith(("left", "right")) for e in base(nx, ny).entries]); r = []; nm = "random"
        for k in range(3):
            if not k or rng.random() < .5:
                a, b = rng.uniform(.03, .2, 2); t = max(1., (a + b) / .24); x = np.where(ew, a / t, b / t) * rng.uniform(.7, 1.3, len(ew))
            r.append(x)
        r = np.array(r, np.float32)
    return Setting(lay, np.ascontiguousarray(r, np.float32), np.ascontiguousarray(sh, np.float32), IMPERFECT if rng.random() < .5 else PERFECT, f"{lay.name or 'grid'} {nm}")
class World:
    """one hour of traffic. slot: where its network lives in the C code, one per World that is in use at the same time"""
    free = list(range(192)); lock = threading.Lock()
    def __init__(s): s.buf = C.create_string_buffer(L.tl_size()); s.p = C.addressof(s.buf); s.seed = C.c_uint64(0); s.lay = None
    def slot_(s):
        if not hasattr(s, "slot"):
            with World.lock: s.slot = World.free.pop()
    def net(s, lay):
        s.slot_()
        if s.lay is not lay: r = lay.rec(); L.ts_setnet(s.slot, ts.P(r)); L.tl_setmap(s.slot); s.lay = lay; s.nj = lay.nx * lay.ny
    def random(s, q, seed=None, phases=6, horizon=3600, end=3300):
        if seed is not None: s.seed.value = seed
        s.net(q.lay); L.tl_random_hour(s.p, s.slot, horizon, phases, *q.drivers, ptr(q.rate), end, ptr(q.share), C.addressof(s.seed)); return s
    def given(s, lay, cars, sigma=0., phases=6, horizon=3600):
        """cars: [(id, depart, edges, speed factor)] in order of departure"""
        s.net(lay); b = base(lay.nx, lay.ny); order = {c: i for i, c in enumerate(sorted(x[0] for x in cars))}; by = {e: [] for e in b.entries}
        for i, c in enumerate(cars): by[c[2][0] + "_0"].append(i)
        idx = [i for e in b.entries for i in by[e]]; n = np.array([len(by[e]) for e in b.entries], np.int32); a = np.array([(cars[i][1], order[cars[i][0]], ts.fnv(cars[i][0]), b.moves(cars[i][2]), cars[i][3]) for i in idx], ts.CAR); L.tl_given_hour(s.p, s.slot, horizon, phases, sigma, ptr(a), ptr(n)); return s
    def result(s): o = np.full(20000, np.nan, np.float32); left = L.tl_result(s.p, ptr(o)); o = o[~np.isnan(o)]; return o, left
    def __del__(s):
        L.tl_free(s.p)
        if hasattr(s, "slot"):
            with World.lock: World.free.append(s.slot)
COEF = np.zeros((3, 6, 4), np.float32)   # served, facing road that is not served, crossing
for p_ in range(6):
    for a_ in range(4): COEF[0 if GREENS[p_] >> a_ & 1 else 1 if a_ % 2 == (p_ if p_ < 2 else (p_ - 2) % 2) else 2, p_, a_] = 1
LT = np.array([[[p == q, p < 2, bool(GREENS[q] & ~GREENS[p])] for p in range(6)] for q in range(6)], np.float32)
def lin(i, o, g=2 ** .5, bias=True):
    l = nn.Linear(i, o, bias=bias); nn.init.orthogonal_(l.weight, g); bias and nn.init.zeros_(l.bias); return l
class Half(nn.Module):
    def __init__(s, e1, e, h, gain):
        super().__init__(); s.e1, s.e2 = lin(FT, e1), lin(e1, e); s.g, s.s, s.x = lin(e, h, 1., False), lin(e, h, 1., False), lin(e, h, 1., False); s.l = lin(3, h, 1.); s.o = lin(h, 1, gain, False)
        s.register_buffer("coef", torch.from_numpy(COEF), persistent=False); s.register_buffer("lt", torch.from_numpy(LT), persistent=False)
    def trunk(s, x, phase, only=None):
        x = x.view(-1, 4, FA); o = x[:, [2, 3, 0, 1]]; h = torch.tanh(s.e2(torch.tanh(s.e1(torch.cat([x, o[..., :NC], o[..., 2 * NC:3 * NC]], -1)))))
        if only is None: return torch.tanh(sum(torch.einsum("pa,nah->nph", s.coef[i], m(h)) for i, m in enumerate((s.g, s.s, s.x))) + s.l(s.lt[phase]))
        c = s.coef[:, only]; return torch.tanh(sum(torch.einsum("na,nah->nh", c[i], m(h)) for i, m in enumerate((s.g, s.s, s.x))) + s.l(s.lt[phase, only]))
class Net(nn.Module):
    def __init__(s, hidden=(64, 64, 128), hold=2.): super().__init__(); s.hidden, s.hold = tuple(hidden), hold; s.a = Half(*hidden, .01); s.c = Half(*hidden, 1.)
    def logits(s, x, phase): z = s.a.o(s.a.trunk(x, phase)).squeeze(-1); return z + s.hold * s.a.lt[phase][..., 0]
    def value(s, x, phase): return s.c.o(s.c.trunk(x, phase, phase)).squeeze(-1)
    def push(s, critic=False):
        a = s.c if critic else s.a; w = lambda m: np.ascontiguousarray(m.weight.detach().numpy().T.astype(np.float32)); b = lambda m: m.bias.detach().numpy().astype(np.float32)
        k = [w(a.e1), b(a.e1), w(a.e2), b(a.e2), w(a.g), w(a.s), w(a.x), w(a.l), b(a.l), w(a.o)]; L.an_set(int(critic), *s.hidden, *[ptr(q) for q in k], 0. if critic else s.hold)
def widen(net, e1, e):
    """the same answers from wider layers: new units start with random inputs and no effect"""
    a1, a, h = net.hidden; new = Net((e1, e, h), net.hold)
    with torch.no_grad():
        for x, y in ((net.a, new.a), (net.c, new.c)):
            y.e1.weight.mul_(.5); y.e1.weight[:a1] = x.e1.weight; y.e1.bias[:a1] = x.e1.bias; y.e2.weight[:a] = 0; y.e2.weight[:a, :a1] = x.e2.weight; y.e2.bias[:a] = x.e2.bias
            for k in ("g", "s", "x"): w = getattr(y, k).weight; w.zero_(); w[:, :a] = getattr(x, k).weight
            y.l.load_state_dict(x.l.state_dict()); y.o.load_state_dict(x.o.state_dict())
    return new
def load(path):
    """a checkpoint of this folder, or a network file of the repository (checkpoints/comparisons/turning), which has no critic"""
    ck = torch.load(path, weights_only=False)
    if "cfg" not in ck:
        L.tl_inputs(1); n = Net(tuple(ck["sizes"]), ck["hold"]); names = dict(e1="e1", e2="e2", served="g", facing="s", crossing="x", change="l", score="o")
        n.a.load_state_dict({f"{names[k.split('.')[0]]}.{k.split('.')[1]}": v for k, v in ck["net"].items()}); return n, dict(hidden=ck["sizes"], hold=ck["hold"])
    L.tl_inputs(int(ck["cfg"].get("signals", 1))); n = Net(tuple(ck["cfg"]["hidden"]), ck["cfg"]["hold"]); n.load_state_dict(ck["net"]); return n, ck["cfg"]
def stats(r): return r.mean(), np.sort(r)[int(np.ceil(.95 * len(r))) - 1]
def run_hours(pool, jobs, run=None, phases=6, horizon=3600):
    """jobs: [(Setting, seed)] -> mean, slowest 5%, unfinished, cars for each hour. Every car counts, and so does the wait to enter"""
    run = run or (lambda w: L.tl_drive(w.p, horizon)); tl = threading.local()
    def one(q):
        if not hasattr(tl, "w"): tl.w = World()
        tl.w.random(q[0], q[1], phases, horizon); run(tl.w); r, left = tl.w.result(); return (*stats(r), left, len(r))
    return np.array(list(pool.map(one, jobs)))
def suite(turns=(.1, .1), hours=16, base_=70_000, scale=1., sizes=(2, 3), kinds=(PERFECT, IMPERFECT)):
    return [(f"{'perfect' if dr == PERFECT else 'imperfect'} {n}x{n} {d}", [(q, (base_ + i) * 1_000_003 + DEMANDS.index(d)) for i in range(hours)]) for dr in kinds for n in sizes for d in DEMANDS for q in [today(n, d, dr, *turns, scale)]]
def random_suite(n=48, seed=4242): rng = np.random.default_rng(seed); return [(q.name, [(q, seed * 1000 + i)]) for i in range(n) for q in [random_setting(rng, project=0.)]]
def score(pool, S, **k):
    r = run_hours(pool, [j for _, js in S for j in js], **k); out = {}; o = 0
    for i, (n, js) in enumerate(S): x = r[o:o + len(js)]; o += len(js); out[n if n not in out else f"{n} #{i}"] = np.array([x[:, 0].mean(), x[:, 1].mean(), x[:, 2].sum(), x[:, 3].sum()])
    return out
gmean = lambda r, k=0: float(np.exp(np.mean([np.log(x[k]) for x in r.values()])))
def table(r):
    """perfect 2x2 a b c | perfect 3x3 a b c | ..."""
    rows = {}
    for n, x in r.items(): k = n.rsplit(" ", 1)[0]; rows.setdefault(k, []).append(f"{x[0]:.2f}/{x[1]:.1f}" + (f"({int(x[2])})" if x[2] else ""))
    return " | ".join(f"{k} " + " ".join(v) for k, v in rows.items())
