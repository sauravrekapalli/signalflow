# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Second by second, car by car: SUMO on any layout against sim.c fed with SUMO's own random numbers.
A car that differs by more than 1e-9 m or m/s is counted, SUMO's state is copied back, and the run goes on.
replay.py [hours] [workers]"""
import os, sys, tempfile, json, time, re
from multiprocessing import get_context
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
def build():
    src = (HERE / "sim.c").read_text()
    def swap(s, a, b): assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
    src = swap(src, "draw(e->key, c, q->depart, e->time)", "sumo_draw(c, q->lane)"); src = swap(src, "wanted(e->sdev, e->key, c, car), sp = top", "G_top[c][car], sp = top")
    hook = r'''
typedef struct { uint32_t s[624]; int i; } MT;   // SUMO: one generator per lane, one number per car and second, front car first
static MT G_mt[2048]; static int G_idx[MAXC][MAXL]; static double G_top[MAXC][MAXDEP];
void rp_rng(int k, uint32_t seed) { MT *m = &G_mt[k]; m->s[0] = seed; for (int i = 1; i < 624; i++) m->s[i] = 1812433253u * (m->s[i-1] ^ (m->s[i-1] >> 30)) + i; m->i = 624; }
void rp_lane(int c, int l, int k) { G_idx[c][l] = k; }
void rp_top(int c, int car, double u) { G_top[c][car] = u; }
static uint32_t mt_next(MT *m) {
  if (m->i >= 624) { for (int k = 0; k < 624; k++) { uint32_t y = (m->s[k] & 0x80000000u) | (m->s[(k+1) % 624] & 0x7fffffffu); m->s[k] = m->s[(k+397) % 624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfu : 0); } m->i = 0; }
  uint32_t y = m->s[m->i++]; y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680u; y ^= (y << 15) & 0xefc60000u; y ^= y >> 18; return y;
}
static double sumo_draw(int c, int lane) { return mt_next(&G_mt[G_idx[c][lane]]) / 4294967296.0; }
'''
    src = swap(src, "// ---- imperfect drivers", hook + "// ---- imperfect drivers") + r'''
void rp_clear(Env *e, int c) { e->road[c].n = 0; }
void rp_put(Env *e, int c, int car, int lane, double pos, double v, int wait, double loss, int late) { Road *r = &e->road[c]; Veh *q = &r->veh[r->n++]; q->pos = pos; q->v = v; q->lane = lane; q->wait = wait; q->loss = loss; q->depart = car; q->late = late; q->top = G_top[c][car]; }
void rp_get(const Env *e, int c, int i, double *o) { const Veh *q = &e->road[c].veh[i]; o[0] = q->wait; o[1] = q->loss; o[2] = q->late; }
'''
    d = Path(tempfile.mkdtemp()); (d / "replay.c").write_text(src); import subprocess; subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-Wno-misleading-indentation", "-o", str(d / "replay.so"), str(d / "replay.c"), "-lm"]); return str(d / "replay.so")
def job(a):
    so, spec, demand, scale, seed, drivers, lights, T = a; import streets as st; from streets import Layout, departures; import libsumo as tr; import traci.constants as K; import ctypes as C
    R = C.CDLL(so); R.fs_size.restype = C.c_size_t; R.rp_top.argtypes = [C.c_int, C.c_int, C.c_double]; R.rp_put.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_double, C.c_double, C.c_int, C.c_double, C.c_int]; R.fs_drivers.argtypes = [C.c_double] * 2; R.geo_set.argtypes = st.lib.geo_set.argtypes; R.geo_size.restype = C.c_size_t; R.fs_reset.argtypes = st.lib.fs_reset.argtypes; R.fs_step.argtypes = st.lib.fs_step.argtypes; R.rp_get.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p]; R.fs_dump.argtypes = [C.c_void_p, C.c_int, C.c_void_p]; R.fs_lights.argtypes = [C.c_void_p, C.c_void_p]
    lay = Layout(*spec); geo = C.create_string_buffer(R.geo_size()); R.geo_set(geo, lay.nx, lay.ny, st.ptr(lay.ew), st.ptr(lay.ns)); nr = np.random.default_rng(seed * 7 + 1); ids = st.names(lay); J = lay.nj; RN = 1024
    with tempfile.TemporaryDirectory() as w:
        w = Path(w); net = st.write_net(lay, w / "n.net.xml"); at = st.lane_table(lay, net); nd, dep = departures(lay, demand, seed, scale); num = st.write_routes(lay, nd, dep, w / "r.rou.xml", drivers)
        order = {n: i for i, n in enumerate(re.findall(r'<lane id="([^"]+)" index=', net.read_text()))}; assert len(order) <= RN
        for k in range(RN): R.rp_rng(k, C.c_uint32(seed + k))
        for n, (c, l) in at.items(): R.rp_lane(c, l, order[n] % RN)
        R.fs_drivers(*drivers); e = C.create_string_buffer(R.fs_size()); trip = np.zeros((int(nd.sum()) + 1, 3), np.float32); dep = np.ascontiguousarray(dep); R.fs_reset(e, geo, T, st.ptr(nd), st.ptr(dep), dep.shape[1], st.ptr(trip), len(trip))
        L = np.zeros((J, 3), np.int32); out = np.zeros((300, 4)); x3 = np.zeros(3); cars = stopped = 0; ev = []; V = (K.VAR_LANE_ID, K.VAR_LANEPOSITION, K.VAR_SPEED); shown = [None] * J
        tr.start([*st.command(net, w / "r.rou.xml", w / "t.xml", seed, T), "--thread-rngs", str(RN)])
        try:
            for t in range(T):
                R.fs_lights(e, st.ptr(L))
                for j, n in enumerate(ids):
                    s = st.show(L[j])
                    if s != shown[j]: tr.trafficlight.setRedYellowGreenState(n, s); shown[j] = s
                want = np.where(nr.random(J) < lights, 1 - L[:, 0], L[:, 0]).astype(np.uint8); tr.simulationStep()
                for v in tr.simulation.getDepartedIDList(): tr.vehicle.subscribe(v, V); c, i = num[v]; R.rp_top(c, i, min(13.89, 13.89 * tr.vehicle.getSpeedFactor(v)))
                R.fs_step(e, st.ptr(want), 1, None); S = [{} for _ in range(lay.nc)]
                if tr.simulation.getStartingTeleportNumber(): T = t; break   # SUMO takes a car off the road that got 0.1 m too close while entering a full street. Not modelled: stop here
                for v, r in tr.vehicle.getAllSubscriptionResults().items(): c, l = at[r[V[0]]]; S[c][num[v][1]] = (l, r[V[1]], r[V[2]])
                for c in range(lay.nc):
                    n = R.fs_dump(e, c, st.ptr(out)); F = {int(o[3]): (int(o[0]), o[1], o[2], i) for i, o in enumerate(out[:n])}; cars += len(S[c]); stopped += sum(x[2] < .1 for x in S[c].values())
                    d = [(t, c, k, F.get(k), S[c].get(k)) for k in set(F) | set(S[c]) if k not in F or k not in S[c] or F[k][0] != S[c][k][0] or abs(F[k][1] - S[c][k][1]) > 1e-9 or abs(F[k][2] - S[c][k][2]) > 1e-9]
                    if d:
                        ev += d; keep = {}
                        for k in F: R.rp_get(e, c, F[k][3], st.ptr(x3)); keep[k] = x3.copy()
                        R.rp_clear(e, c)
                        for k in sorted(S[c]): z = keep.get(k, np.zeros(3)); R.rp_put(e, c, k, S[c][k][0], S[c][k][1], S[c][k][2], int(z[0]), float(z[1]), int(z[2]))
        finally: tr.close()
        q = C.c_int(); R.fs_loss.restype = C.c_double; tot = R.fs_loss(e, C.byref(q)); m = st.read_trips(w / "t.xml")
        mine = trip[:q.value]; res = dict(layout=lay.name, demand=demand, scale=scale, drivers=drivers, lights=lights, seconds=t + 1, car_seconds=cars, stopped=int(stopped), differ=len(ev), sumo=[round(float(x), 3) for x in m], copy=[round(float(tot / max(1, q.value)), 3), q.value, int(mine[:, 1].sum())], first=[(x[0], x[1], x[2], x[3] and x[3][:3], x[4]) for x in ev[:2]])
    return res
def random_layout(rng, kind):
    nx, ny = rng.integers(2, 5, 2)
    if kind == "every street": return (int(nx), int(ny), rng.uniform(100, 400, (ny, nx + 1)), rng.uniform(100, 400, (nx, ny + 1)), f"{nx}x{ny} every street its own")
    return (int(nx), int(ny), rng.uniform(100, 400, nx + 1), rng.uniform(100, 400, ny + 1), f"{nx}x{ny} uneven rows and columns")
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12; W = int(sys.argv[2]) if len(sys.argv) > 2 else 4; T = int(sys.argv[3]) if len(sys.argv) > 3 else 1200; so = build(); rng = np.random.default_rng(5); jobs = []
    for i in range(n):
        spec = random_layout(rng, "every street" if i % 2 else "uneven"); jobs.append((so, spec, ("balanced", "rush_ew", "shifting")[i % 3], float(rng.uniform(.5, 1.5)), 40 + i, (0., 0.) if (i // 2) % 2 else (.5, .1), float(rng.choice([.03, .08, .2])), T))
    t = time.time(); tot = np.zeros(3, np.int64)
    with get_context("spawn").Pool(W) as p:
        for r in p.imap(job, jobs): print(json.dumps(r, default=float), flush=True); tot += (r["car_seconds"], r["stopped"], r["differ"])
    print(f"TOTAL {tot[0]} car-seconds, {tot[1]} of them stopped, {tot[2]} differ  {time.time() - t:.0f}s")
