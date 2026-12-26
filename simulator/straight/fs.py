# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""ctypes wrapper around fastsim.so."""
import ctypes as C, numpy as np, random, os
_d = os.path.dirname(os.path.abspath(__file__))
lib = C.CDLL(os.path.join(_d, "fastsim.so"))
lib.fs_size.restype = C.c_size_t
dp = np.ctypeslib.ndpointer(np.float64, flags="C"); ip = np.ctypeslib.ndpointer(np.int32, flags="C")
lib.fs_reset.argtypes = [C.c_void_p, C.c_int, ip, ip, C.c_int, C.c_void_p, C.c_int]
lib.fs_step.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
lib.fs_dump.argtypes = [C.c_void_p, C.c_int, dp]
lib.fs_lights.argtypes = [C.c_void_p, ip]
lib.fs_loss.argtypes = [C.c_void_p, C.POINTER(C.c_int)]; lib.fs_loss.restype = C.c_double
lib.fs_set_light.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
STRIDE = 1200
RATE = {"balanced": (.08, .08), "rush_ew": (.20, .04), "rush_ns": (.04, .20)}  # (ew, ns)
def periods(dem, end=3300):
    if dem != "shifting": return [(0, end, dem)]
    a, b = end // 3, 2 * end // 3
    return [(0, a, "rush_ew"), (a, b, "balanced"), (b, end, "rush_ns")]
def departures(N, dem, seed, end=3300):
    """Same draws as signalflow.scenarios.departures: roads in (direction, entry edge) order."""
    rng = random.Random(seed); nd = np.zeros(4 * N, np.int32); out = np.zeros((4 * N, STRIDE), np.int32)
    c = 0
    for d in ("east", "north", "south", "west"):
        for _ in range(N):
            k = 0
            for s, e, p in periods(dem, end):
                pr = RATE[p][0 if d in ("east", "west") else 1]
                for t in range(s, e):
                    if rng.random() < pr: out[c, k] = t; k += 1
            nd[c] = k; c += 1
    return nd, out
class Sim:
    def __init__(self, N):
        self.N = N; lib.fs_geometry(N); self.buf = C.create_string_buffer(lib.fs_size()); self.trip = np.zeros(6000, np.float32)
    def reset(self, dem, seed, horizon=3600):
        nd, dep = departures(self.N, dem, seed); self.nd = nd
        lib.fs_reset(self.buf, horizon, nd, np.ascontiguousarray(dep), STRIDE, self.trip.ctypes.data, len(self.trip))
    def step(self, want, sec=1):
        w = np.asarray(want, np.uint8); r = np.zeros(self.N ** 2)
        done = lib.fs_step(self.buf, w.ctypes.data, sec, r.ctypes.data); return r, bool(done)
    def dump(self, c):
        o = np.zeros(4 * 160); n = lib.fs_dump(self.buf, c, o); return o[:4 * n].reshape(n, 4)
    def lights(self):
        o = np.zeros(3 * self.N ** 2, np.int32); lib.fs_lights(self.buf, o); return o.reshape(-1, 3)
    def result(self):
        n = C.c_int(); t = lib.fs_loss(self.buf, C.byref(n)); L = np.sort(self.trip[:n.value])
        return t / max(1, n.value), n.value, float(L[int(np.ceil(.95 * n.value)) - 1]), int(self.nd.sum())
