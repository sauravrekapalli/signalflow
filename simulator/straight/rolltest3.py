# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""One-step lookahead on a 1 s approach-net policy. rolltest3.py CKPT DEMAND SPECS a-b   spec = H:K:margin (seconds, futures)"""
import os, sys, ctypes as C, numpy as np, torch, time
os.environ.setdefault("VECLIB", "roll3.so")
from vecenv2 import Vec, lib
from fs import departures, RATE, periods
from multiprocessing import Pool
P = C.c_void_p; F = C.c_float; I = C.c_int
lib.net3_set.argtypes = [I] * 5 + [P] * 7 + [F]; lib.net_logit.argtypes = [P]; lib.net_logit.restype = F
lib.roll_episode.argtypes = [P, I, I, I, P, I, C.c_double, C.c_uint64, C.c_double, P]; lib.fs_layout.argtypes = [I] * 5
KEEP = []
def load(path, which="final"):
    d = torch.load(path, weights_only=False); c = d["cfg"]; s = d[which]; lib.fs_layout(c["slow"], c["down"], c["cross"], c["flow"], c["fut"])
    w = lambda k: np.ascontiguousarray(s[k + ".weight"].numpy().T, np.float32); b = lambda k: np.ascontiguousarray(s[k + ".bias"].numpy(), np.float32)
    a = [w("a.enc.0"), b("a.enc.0"), w("a.enc.2"), b("a.enc.2"), w("a.head.0"), b("a.head.0"), w("a.head.2")]; KEEP.append(a)
    lib.net3_set(lib.fs_fd(), lib.fs_fa(), a[0].shape[1], a[4].shape[1], 6, *[x.ctypes.data for x in a], float(s["a.head.2.bias"][0])); return c
def one(a):
    path, demand, seed, H, K, margin, N = a; load(path); v = Vec(N, 1, 1, 0); v.reset(0, *departures(N, demand, seed))
    ew, ns = RATE[demand] if demand in RATE else (.12, .12); rate = np.array([ew] * N + [ns] * 2 * N + [ew] * N, np.float32); out = np.zeros(3)
    lib.roll_episode(v.buf, 1, H, K, rate.ctypes.data, 3300, 1.0, seed * 7919 + 1, margin, out.ctypes.data)
    return (*v.result(0)[:2], *out)
if __name__ == "__main__":
    path, demand = sys.argv[1:3]; a, b = map(int, sys.argv[4].split("-")); N = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    with Pool(int(os.environ.get("NP", 4))) as pool:
        for spec in sys.argv[3].split(","):
            H, K, m = spec.split(":"); t = time.time(); r = np.array(pool.map(one, [(path, demand, s, int(H), int(K), float(m), N) for s in range(a, b)], chunksize=1))
            print(f"{path.split('/')[-1]} {demand} H={H}s K={K} margin={m}: {r[:,0].mean():.3f}/{r[:,1].mean():.2f}  decisions={r[:,2].mean():.0f} changed={r[:,3].mean():.0f} {time.time()-t:.0f}s", flush=True)
