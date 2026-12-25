# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Collector for comparisons with fresh futures, thinned so that examples are far apart in time. Also: fresh.py CKPT OUT N EXAMPLES p K H SEED [halves]"""
import os; os.environ.setdefault("VECLIB", "roll9.so")
import sys, time; from exact import *; from ev2 import load; from fs import RATE, periods; from vecenv2 import DRIVERS, MIX
lib.roll_fresh.argtypes = [P, I, C.c_double, C.c_double, I, I, P, I, P, I, P, P, P, C.c_double, C.c_double, C.c_double, P, P]; lib.roll_fresh.restype = I
def rates(N, dem):
    """Arrival rates per road for the three thirds of the hour."""
    p = [x[2] for x in periods(dem)]; p = p if len(p) == 3 else p * 3
    return np.array([[RATE[q][0]] * N + [RATE[q][1]] * 2 * N + [RATE[q][0]] * N for q in p], np.float32)
class Fresh:
    def __init__(self, N, demands, envs, rng, dim, cap=4000):
        self.N, self.demands, self.envs, self.rng, self.cap, self.dim = N, demands, envs, rng, cap, dim; lib.fs_geometry(N); self.v = Vec(N, envs, 1, 0); self.sz = lib.fs_size(); self.rate = [rates(N, demands[i % len(demands)]) for i in range(envs)]
        self.ob = np.zeros((envs, cap, dim), np.float32); self.g = np.zeros((4, envs, cap), np.float32); self.seeds = [C.c_uint64(int(rng.integers(1 << 62))) for _ in range(envs)]; self.fresh = True
    def new(self, i):
        d = DRIVERS if MIX >= 1 or (i // len(self.demands)) % 2 else (0., 0.)   # MIX below 1: every other hour has perfect drivers
        if MIX == .75 and d[0]: u = self.rng.random(); d = (DRIVERS[0] * u, DRIVERS[1] * u)   # and the rest any strength up to the full one
        self.v.reset(i, *fast_departures(self.N, self.demands[i % len(self.demands)], self.rng), drivers=d)
    def collect(self, pool, want, p, eps, H, K=1, focus=(-2.5, 3.5, .1), halves=False, half=False):
        """Drive every environment until about `want` examples exist. Returns inputs, G, demand index, sampling share, the network's answer (and G of the odd futures)."""
        lib.fs_geometry(self.N); t = np.zeros(self.envs, np.int32); out = []; got = 0; f16 = np.float16 if half else np.float32
        run = lambda i, s, q: lib.roll_fresh(C.byref(self.v.buf, self.sz * i), s, q, eps, H, K, self.rate[i].ctypes.data, 3300, C.addressof(self.seeds[i]), self.cap, self.ob[i].ctypes.data, self.g[0, i].ctypes.data, self.g[3, i].ctypes.data if halves else None, *focus, self.g[1, i].ctypes.data, self.g[2, i].ctypes.data)
        if self.fresh:
            for i in range(self.envs): self.new(i)
            list(pool.map(lambda i: run(i, (i // len(self.demands)) * len(self.demands) * 3600 // self.envs, 0.), range(self.envs))); self.fresh = False
        while got < want:
            n = list(pool.map(lambda i: run(i, 900, p), range(self.envs))); got += sum(n); assert max(n) < self.cap
            out += [(self.ob[i, :k].astype(f16), self.g[0, i, :k].copy(), np.full(k, i % len(self.demands), np.int8), self.g[1, i, :k].copy(), self.g[2, i, :k].copy()) + ((self.g[3, i, :k].copy(),) if halves else ()) for i, k in enumerate(n)]
            lib.fs_vec_time(self.v.buf, self.envs, t.ctypes.data)
            for i in np.flatnonzero(t >= 3600): self.new(i)
        return [np.concatenate(x) for x in zip(*out)]
if __name__ == "__main__":
    ck, out, N, want, p, K, H, seed = sys.argv[1:9]; N, want, K, H, seed = int(N), int(float(want)), int(K), int(H), int(seed); halves = len(sys.argv) > 9; c, net = load(ck); push(net); dem = ["balanced", "rush_ew", "shifting"]; t = time.time()
    with ThreadPoolExecutor(int(os.environ.get("NP", 4))) as pool: X = Fresh(N, dem, 48, np.random.default_rng(seed), net.n.obs_dim).collect(pool, want, float(p), .02, H, K, halves=halves, half=True)
    np.savez(out, **dict(zip("ogepzh", X))); print(ck, N, "examples", len(X[1]), f"{time.time()-t:.0f}s", flush=True)
