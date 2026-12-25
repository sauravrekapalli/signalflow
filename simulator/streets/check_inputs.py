# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""view.c against the same definitions written out in plain Python, on random layouts."""
import sys
from net import *; from settings import *
def cells(xs, ws=None, n=29):
    o = np.zeros(n + 2)
    for x, w in zip(xs, ws if ws is not None else [1.] * len(xs)):
        u = max(x / 13.89 - .5, 0.); i = int(u)
        if u < n: o[i] += w * (1 - (u - i)); o[i + 1] += w * (u - i)
    return np.minimum(1, o[:n] * 7.5 / 13.89)
def reference(lay, cars, lights, last=None, flow=None):
    """cars: list of (road, metres from the start of the road, speed, on a junction?). last: seconds of the last finished green, north-south and east-west, per light. flow: Flow.x"""
    last = last if last is not None else [(0, 0)] * lay.nj
    L, S = lay.lanes(); nx, ny = lay.nx, lay.ny; sg = lambda j, ax: [lights[j][0] == ax, lights[j][0] != ax, lights[j][2] > 0, 0 if lights[j][2] else lights[j][1] / 60]; out = []
    def road(j, d): col, row = j // ny, j % ny; return {0: (ny + col, row), 1: (row, col), 2: (ny + nx + col, ny - 1 - row), 3: (ny + 2 * nx + row, nx - 1 - col)}[d]
    def light(c, k):   # the k-th light on road c
        if c < ny: return k * ny + c
        if c < ny + nx: return (c - ny) * ny + k
        if c < ny + 2 * nx: return (c - ny - nx) * ny + ny - 1 - k
        return (nx - 1 - k) * ny + c - ny - 2 * nx
    def hat(m): u = min(max((m / 13.89 - 6) / 2, 0), 12); return np.maximum(0, 1 - abs(np.arange(13) - u))
    by = {}
    for c, X, v, on in cars: by.setdefault(c, []).append((X, v, on))
    def approach(c, k, lo=0, hi=1):   # cars that still pass light k, with lo..hi lights of this road between them and it
        return [(S[c, k] - X, 1 - v / 13.89) for X, v, on in by.get(c, []) if X <= S[c, k] and lo <= sum(X <= S[c, q] for q in range(k)) <= hi]
    for j in range(lay.nj):
        row = []
        for d in range(4):
            c, k = road(j, d); K = nx if d & 1 else ny; ax = d & 1; near = approach(c, k); lane = [(X, v) for X, v, on in by.get(c, []) if not on and X <= S[c, k] and all(X > S[c, q] for q in range(k))]; cap = L[c, 2 * k] / 7.5
            st = lambda c_, k_: cells([x for x, _ in approach(c_, k_)])[:14]; zero = np.zeros(14); dn = light(c, k + 1) if k + 1 < K else None; up = light(c, k - 1) if k else None
            f = [*cells([x for x, _ in near]), min(1, len(lane) / cap), min(1, sum(v < .1 for _, v in lane) / cap), *(sg(dn, ax) if dn is not None else [0] * 4), *(sg(up, ax) if up is not None else [0] * 4), *(st(c, k + 1) if dn is not None else zero)]
            for q in (dn, up): f += list(st(*road(q, (d + 1) & 3)) + st(*road(q, (d + 3) & 3)) if q is not None else zero)
            f += list(cells(*zip(*near)) if near else np.zeros(29)); b = approach(c, k, 1, 1); f += list(cells([x for x, _ in b])) + list(cells(*zip(*b)) if b else np.zeros(29)); f += list(cells([x for x, _ in approach(c, k, 2, 9)]))
            du = S[c, k] - (S[c, k - 1] if k else 0); dd = S[c, k + 1] - S[c, k] if k + 1 < K else 0; f += [du / 400, dd / 400, *hat(du), *(hat(dd) if k + 1 < K else np.zeros(13))]
            past = [(X - S[c, k], k + 1 < K and X > S[c, k + 1]) for X, v, on in by.get(c, []) if X > S[c, k]]; f += list(cells([x for x, far in past if not far])) + list(cells([x for x, far in past if far]))
            f += [*sg(light(c, k + 2), ax), (S[c, k + 2] - S[c, k]) / 400] if k + 2 < K else [0] * 5; f += [*sg(light(c, k - 2), ax), (S[c, k] - S[c, k - 2]) / 400] if k > 1 else [0] * 5
            f += [5 * flow[c, k], 5 * flow[c, 0]] if flow is not None else [0, 0]; q = [(X, v) for X, v, on in by.get(c, []) if k + 1 < K and not on and S[c, k] < X <= S[c, k + 1]]; f += [len(lane) / 25, sum(v < .1 for _, v in lane) / 25, min(1, len(q) / (L[c, 2 * k + 2] / 7.5)) if k + 1 < K else 0, sum(v < .1 for _, v in q) / 25 if k + 1 < K else 0]
            far = np.zeros(12)
            for x, _ in approach(c, k, 0, 99):
                u = (x / 13.89 - 29.5) / 3
                if 0 <= u < 10: far[int(u)] += 1 - u % 1; far[int(u) + 1] += u % 1
            f += list(np.minimum(1, far[:10] * 7.5 / 13.89 / 3))
            for q in (j, dn, up, light(c, k + 2) if k + 2 < K else None, light(c, k - 2) if k > 1 else None): f += [last[q][ax] / 60, last[q][1 - ax] / 60] if q is not None else [0, 0]
            rest = lambda c_, k_: cells([x for x, _ in approach(c_, k_)])[14:]
            for q in (dn, up): f += list(rest(*road(q, (d + 1) & 3)) + rest(*road(q, (d + 3) & 3)) if q is not None else np.zeros(15))
            f += list(rest(c, k + 1) if dn is not None else np.zeros(15)); row += f
        p, el, y = lights[j]; out.append(row + [p == 1, 1 if y else el + 1 >= 10, y > 0, 0 if y else el / 60])
    return np.array(out, float)
if __name__ == "__main__":
    rng = np.random.default_rng(3); mask = mask_of(BLOCKS); dim = lib.roll_view(mask); worst = 0; n = 0; nz = np.zeros(4 * dim + 4)
    for _ in range(12):
        s = random_setting(rng); v = Sims(1); v.reset(0, s.lay, *s.traffic(rng), s.drivers); L, S = s.lay.lanes(); B = np.concatenate([np.zeros((len(L), 1)), L.cumsum(1)], 1)
        last = np.zeros((s.lay.nj, 2)); flow = Flow(s.lay)
        for t in range(600):
            lt = v.lights(0); v.step(0, np.where(rng.random(s.lay.nj) < .08, 1 - lt[:, 0], lt[:, 0]))
            for j, (p, el, y) in enumerate(v.lights(0)):
                if y == 4: last[j, p] = el + 1
            flow.second(((c, i), c, int(l)) for c in range(s.lay.nc) for l, _, _, i in v.cars(0, c))
            if t % 60 == 59:
                cars = [(c, B[c, int(l)] + p, sp, int(l) & 1) for c in range(s.lay.nc) for l, p, sp, _ in v.cars(0, c)]; a = v.view(0, dim); b = reference(s.lay, cars, v.lights(0), last, flow.x); worst = max(worst, abs(a - b).max()); n += len(a); nz += (a != 0).sum(0)
                if worst > 1e-4: i, j = np.argwhere(abs(a - b) > 1e-4)[0]; print("differs", s.lay.name, t, "light", i, "approach", j // dim, "input", j % dim, a[i, j], b[i, j]); sys.exit(1)
    print(f"{n} lights on 12 random layouts, {dim} inputs per approach: largest difference {worst:.1e}, inputs never seen above zero: {np.flatnonzero(nz == 0).tolist()}")
    net = Net(mask, 64, 128); torch.nn.init.normal_(net.o.weight); net.push(); w = np.zeros(25, np.uint8); z = np.zeros(25, np.float32); lib.answers(v.at(0), ptr(w), ptr(z))
    with torch.no_grad(): y = net(torch.from_numpy(a)).numpy()
    gap = np.abs(z[:s.lay.nj] - y)[z[:s.lay.nj] != 0].max(); print("network, C against torch:", gap, (z != 0).sum(), "lights open"); assert gap < 1e-4
