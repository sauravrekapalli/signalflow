# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Python side of the fast simulator with turning cars: networks as SUMO sees them (nets/*.dump), an hour of traffic, and running it."""
import ctypes, os, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
ML, MK, MJ, MF, MFL = 340, 460, 16, 12, 10
ENTRY, EXIT, INNER, EXIT_AFTER, CONT, HASFOES = 1, 2, 4, 8, 16, 32
i2, u1, f8 = np.int16, np.uint8, np.float64
FOE = np.dtype([("lane", i2), ("flag", u1), ("st", u1), ("ss", u1), ("cont", u1), ("diff", u1), ("lbc", f8), ("cw", f8), ("fcw", f8), ("flbc", f8), ("fdc", f8)], align=True)
LINK = np.dtype([(k, i2) for k in ("from", "to", "via", "ib", "tl", "idx", "entry")] + [("bits", u1), ("state", "S1"), ("len", f8), ("sag", f8), ("nfl", i2), ("nfo", i2), ("fl", i2, MFL), ("foe", FOE, MF)], align=True)
NET = np.dtype([("nl", "i4"), ("nk", "i4"), ("nj", "i4"), ("ne", "i4"), ("len", f8, ML), ("vm", f8, ML), ("in", u1, ML), ("nout", u1, ML), ("out", i2, (ML, 3)), ("pred", i2, ML), ("jun", i2, ML), ("lentry", i2, ML), ("srank", i2, ML), ("num", i2, ML), ("bynum", i2, ML),
                ("road", i2, (MJ, 4)), ("entry", i2, 4 * MJ), ("resp", u1, (12, 12)), ("link", LINK, MK)], align=True)
CAR = np.dtype([("depart", "i4"), ("rank", "i4"), ("key", "u8"), ("moves", "u8"), ("sf", f8)], align=True)
lib = ctypes.CDLL(os.environ.get("TS_LIB", str(H / "libts.so")))
lib.ts_sizes.restype = ctypes.c_size_t
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
for i, d in enumerate((FOE, LINK, NET)): assert lib.ts_sizes(i) == d.itemsize, (i, lib.ts_sizes(i), d.itemsize)
assert lib.ts_sizes(4) == CAR.itemsize
ENVSIZE = lib.ts_sizes(3)
class Net:
    """A network from a dump, in the layout the C code uses."""
    def __init__(self, path, lengths=None):
        lanes, links = [], []
        for line in Path(path).read_text().splitlines():
            w = line.split()
            if w[0] == "LANE": lanes.append(w[1:])
            elif w[0] == "LINK": links.append(dict(w=w[1:], fl=[], foe=[]))
            elif w[0] == "FOELINK": links[-1]["fl"].append(tuple(w[1:]))
            elif w[0] == "FOELANE": links[-1]["foe"].append(w[1:])
        self.lanes = [l[0] for l in lanes]; L = {n: i for i, n in enumerate(self.lanes)}
        jn = sorted({l[7] for l in lanes if l[4] == "1"}); J = {n: i for i, n in enumerate(jn)}; self.junctions = jn
        n = np.zeros(1, NET); N = n[0]; N["nl"], N["nk"], N["nj"] = len(lanes), len(links), len(jn)
        num = np.array([int(l[1]) for l in lanes]); names = [l[0] for l in lanes]
        N["srank"][:len(lanes)] = np.argsort(np.argsort(names)); N["num"][:len(lanes)] = num; N["bynum"][:len(lanes)] = np.argsort(num)
        lk = {}
        for i, k in enumerate(links): w = k["w"]; lk[(w[0], w[2] if w[2] != "-" else w[1])] = i
        self.link = lk
        for i, l in enumerate(lanes):
            N["len"][i] = float(l[2]) if lengths is None or l[4] == "1" else lengths.get(l[0], float(l[2])); N["vm"][i] = float(l[3]); N["in"][i] = l[4] == "1"; N["pred"][i] = L.get(l[5], -1 - i % 1 - 1)
            j = l[7] if l[4] == "1" else l[8]; N["jun"][i] = J.get(j, -1); outs = [q for q, k in enumerate(links) if k["w"][0] == l[0]]; N["nout"][i] = len(outs); N["out"][i][:len(outs)] = outs
        for i, l in enumerate(lanes):   # streets that leave the network belong to the junction they come from, for bookkeeping only
            if N["jun"][i] < 0: N["jun"][i] = J[next(k["w"][0] for k in links if k["w"][1] == l[0] and k["w"][2] == "-").split("_")[0][1:]]
        ent = [i for i, l in enumerate(lanes) if l[4] == "0" and l[5] == "-"]; N["ne"] = len(ent); N["entry"][:len(ent)] = ent; self.entries = [self.lanes[i] for i in ent]
        def entry_of(lane):   # the link by which a car entered the junction it is on
            w = next(k for k in links if k["w"][2] == lane)
            return entry_of(w["w"][0]) if w["w"][0].startswith(":") else lk[(w["w"][0], lane)]
        for i, l in enumerate(lanes): N["lentry"][i] = entry_of(l[0]) if l[4] == "1" else -1
        normal = lambda lane: links[entry_of(lane)]["w"][0] if lane.startswith(":") else lane
        for i, k in enumerate(links):
            w = k["w"]; K = N["link"][i]; via, ib = w[2], w[3]
            K["from"], K["to"], K["via"], K["ib"] = L[w[0]], L[w[1]], L.get(via, -1), L.get(ib, -1)
            K["tl"] = J[w[6]] if w[6] != "-" else -1; K["idx"] = int(w[5]); assert K["tl"] < 0 or int(w[7]) == int(w[5]); K["state"] = w[4].encode(); K["len"] = float(w[8]); assert float(w[9]) == 4.5
            hf, cont, kc, en, ex, inn, exa = (int(x) for x in w[10:17]); assert kc
            K["bits"] = ENTRY * en + EXIT * ex + INNER * inn + EXIT_AFTER * exa + CONT * cont + HASFOES * hf
            K["entry"] = i if en else entry_of(ib); R = float(w[18]); K["sag"] = R - np.sqrt(R * R - 0.25 * 7. * 7.) if R > 0 else 0.
            if en:
                for b, c in enumerate(w[19]): N["resp"][int(w[5])][b] = int(c)
            K["nfl"] = len(k["fl"]); K["fl"][:len(k["fl"])] = [lk[f] for f in k["fl"]]; K["nfo"] = len(k["foe"])
            for m, f in enumerate(k["foe"]):
                F = K["foe"][m]; fl = f[0]; fx = links[int(N["out"][L[fl]][0])]["w"]; finn = int(fx[15])
                st = w[1] == fx[1] and not inn and not finn; ss = normal(ib) == normal(fl)
                F["lane"] = L[fl]; F["flag"] = int(f[5]); F["st"] = st; F["ss"] = ss; F["cont"] = finn and not (inn or exa); F["lbc"] = float(f[1]); F["flbc"] = float(f[3]); F["fdc"] = float(lanes[L[fl]][2]) - float(f[3])
                F["cw"] = 0 if st or ss else float(f[2]); F["fcw"] = 0 if st or ss else float(f[4]); F["diff"] = links[entry_of(ib)]["w"][0] != links[entry_of(fl)]["w"][0]
        for (a, b), i in lk.items():
            w = links[i]["w"]
            if w[13] == "1" and int(w[5]) % 3 == 0: N["road"][J[w[6]]][int(w[5]) // 3] = L[a]
        self.rec = n; self.L = L; self.lk = links
    def moves(self, edges):
        m = 0; lane = edges[0] + "_0"
        for i, e in enumerate(edges[1:]):
            outs = [self.lk[q]["w"][1] for q in self.rec[0]["out"][self.L[lane]][:3]]; lane = e + "_0"; m |= outs.index(lane) << (2 * i)
        return m
def fnv(s):
    h = 0xcbf29ce484222325
    for c in s.encode(): h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return h
class Hour:
    """One simulated hour: cars = [(id, depart, edges, speed factor)] in order of departure."""
    def __init__(self, net, slot, cars, sigma=0.):
        self.net = net; self.n = len(cars); order = {c: i for i, c in enumerate(sorted(x[0] for x in cars))}
        by = {e: [] for e in net.entries}
        for i, c in enumerate(cars): by[c[2][0] + "_0"].append(i)
        idx = [i for e in net.entries for i in by[e]]; self.ids = np.array(idx, np.int32); self.cnt = np.array([len(by[e]) for e in net.entries], np.int32)
        self.cars = np.array([(cars[i][1], order[cars[i][0]], fnv(cars[i][0]), net.moves(cars[i][2]), cars[i][3]) for i in idx], CAR)
        self.trip = np.full(self.n, np.nan, np.float32); self.delay = np.full(self.n, np.nan, np.float32); self.env = np.zeros(ENVSIZE // 8 + 1, np.uint64)
        lib.ts_reset(P(self.env), slot, ctypes.c_double(sigma), P(self.cars), P(self.ids), P(self.cnt), P(self.trip), P(self.delay))
    def dump(self):
        a = np.zeros((2600, 4), np.int32); d = np.zeros((2600, 3)); n = lib.ts_dump(P(self.env), P(a), P(d)); return a[:n], d[:n]
    def stat(self): o = np.zeros(5, np.int32); lib.ts_stat(P(self.env), P(o)); return o
def use(net, slot=0): lib.ts_setnet(slot, P(net.rec))
