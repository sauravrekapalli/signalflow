# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
import ctypes as C, numpy as np, os
from fs import departures, RATE, periods, STRIDE
lib = C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("VECLIB", "obs2.so")))
P = C.c_void_p; I = C.c_int
lib.fs_size.restype = C.c_size_t; lib.fs_vec_loss.restype = C.c_double
lib.fs_vec_obs.argtypes = [P, I, I, I, I, P, P]; lib.fs_vec_step.argtypes = [P, I, P, I, P, P]
lib.fs_vec_phase.argtypes = [P, I, P]; lib.fs_vec_time.argtypes = [P, I, P]
lib.fs_vec_reset.argtypes = [P, I, I, P, P, I, P, I]; lib.fs_vec_loss.argtypes = [P, I, P]

lib.fs_drivers.argtypes = [C.c_double, C.c_double]
DRIVERS = tuple(map(float, os.environ.get("DRV", "0,0").split(",")))   # sigma, speed spread
MIX = float(os.environ.get("MIX", "1"))   # share of training hours that have those drivers. The others have perfect ones.
lib.fs_drivers(*DRIVERS)
FAIR = float(os.environ.get("FAIR", "0"))   # extra weight of a lost second per second the car has already lost. Changes what is trained on, not the scores
lib.fs_fair.argtypes = [C.c_double]; lib.fs_fair(FAIR)

def fast_departures(N, dem, rng, end=3300):
    """Same distribution as the repo's demand, drawn with numpy. For training only."""
    out = np.zeros((4 * N, STRIDE), np.int32); nd = np.zeros(4 * N, np.int32)
    pr = np.zeros((4 * N, end))
    for s, e, p in periods(dem, end):
        ew, ns = RATE[p]; pr[:N, s:e] = ew; pr[N:3 * N, s:e] = ns; pr[3 * N:, s:e] = ew
    hit = rng.random((4 * N, end)) < pr
    for c in range(4 * N):
        t = np.flatnonzero(hit[c]); nd[c] = len(t); out[c, :len(t)] = t
    return nd, out
class Vec:
    def __init__(self, N, n, interval, mode=0):
        lib.fs_geometry(N); self.N, self.n, self.nj, self.dt, self.mode = N, n, N * N, interval, mode
        self.buf = C.create_string_buffer(lib.fs_size() * n); self.dim = {2: 45, 4: 161, 5: 385}.get(mode) or lib.fs_dim()
        m = n * self.nj; self.idx = np.zeros(m, np.int32); self.ob = np.zeros((m, self.dim), np.float32)
        self.rew = np.zeros((n, self.nj)); self.done = np.zeros(n, np.uint8); self.ph = np.zeros(m, np.uint8)
        self.trip = np.zeros((n, 6000), np.float32); self.sched = np.zeros(n, np.int64)
    def reset(self, i, nd, dep, horizon=3600, drivers=DRIVERS):
        lib.fs_drivers(*drivers)
        dep = np.ascontiguousarray(dep); self.sched[i] = nd.sum()
        lib.fs_vec_reset(self.buf, i, horizon, nd.ctypes.data, dep.ctypes.data, STRIDE, self.trip[i].ctypes.data, 6000)
    def observe(self, all=False):
        m = lib.fs_vec_obs(self.buf, self.n, self.dt, self.mode, int(all), self.idx.ctypes.data, self.ob.ctypes.data)
        return self.idx[:m], self.ob[:m]
    def step(self, switch):
        """switch: uint8 (n*nj), 1 asks to leave the current green."""
        lib.fs_vec_phase(self.buf, self.n, self.ph.ctypes.data); w = self.ph ^ switch
        lib.fs_vec_step(self.buf, self.n, w.ctypes.data, self.dt, self.rew.ctypes.data, self.done.ctypes.data)
        return self.rew, self.done
    def result(self, i):
        n = C.c_int(); t = lib.fs_vec_loss(self.buf, i, C.byref(n)); L = np.sort(self.trip[i, :n.value])
        return t / max(1, n.value), float(L[int(np.ceil(.95 * n.value)) - 1]) if n.value else 0., n.value, int(self.sched[i])
