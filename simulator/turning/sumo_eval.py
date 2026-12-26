# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Scores in SUMO as the project installs it, with SUMO's own random drivers. Every car counts, finished or not, and so does its wait to enter.
sumo_eval.py WHAT SEEDS CONTROLLER...   WHAT: turns | straight | many (20% left, 20% right) on the project's grids and departures, or a file with layouts (layouts.json)
CONTROLLER: a checkpoint, ahead=K,H,margin@checkpoint (looks ahead in simulation, e.g. ahead=16,60,0.4@runs/any-0.pt), actuated, a file of fixed plans (plans*.json) or of hand-written rules (rules*.json). env: DRV=0.5,0.1 GRIDS=2,3 SCALE=1 NP=4"""
import subprocess, tempfile, json, xml.etree.ElementTree as ET; from sumonet import *; from signalflow.domain import TrainSeed; import signalflow.scenarios as sc
PROG = (("GGgrrrGGgrrr", 30, 10, 60), ("yyyrrryyyrrr", 4, 4, 4), ("rrrGGgrrrGGg", 30, 10, 60), ("rrryyyrrryyy", 4, 4, 4))
def project_cars(n, demand, pl, pr, seed, scale, end=3300):
    """the project's departures for this seed, each car turning left with probability pl and right with pr at every light"""
    import random; b = base(n, n); xml = Path(HERE) / f"nets/{n}x{n}.net.xml"; roads = sc.corridors(xml); rng = random.Random(seed * 7919 + 13); p0 = sc.probability; R = b.rec[0]; out = []
    if scale != 1.: sc.probability = lambda d, x: scale * p0(d, x)
    for v in sc.departures(roads, sc.scenario_by_name(f"grid_{n}x{n}-{demand}").demand, TrainSeed(seed), end):
        l = b.L[v.edges[0] + "_0"]; e = [v.edges[0]]
        while R["nout"][l]: u = rng.random(); m = (2 if u < pl else 0 if u < pl + pr else 1) if pl + pr else 1; l = int(R["link"][R["out"][l][m]]["to"]); e.append(b.lanes[l][:-2])
        out.append((v.vehicle_id, v.depart_s, tuple(e)))
    sc.probability = p0; return out
def drive(cmd, lay, path, cars, par=None, share=None):
    import libsumo as T; torch.set_num_threads(1); cfg = dict(phases=6)
    if par is None: net, cfg = load(path); net.push()
    else: par = np.array(par, np.float64)
    b = base(lay.nx, lay.ny); J = b.junctions; w = World(); w.net(lay); L.tl_dark(w.p); sig = np.zeros((len(J), 12), "S1"); want = np.zeros(16, np.uint8); mv = {c[0]: b.moves(c[2]) for c in cars}; T.start(cmd)
    for t in range(3600):
        rows = []
        for v in T.vehicle.getIDList(): l = T.vehicle.getLaneID(v); rows.append((b.L[l], -T.vehicle.getLanePosition(v), T.vehicle.getSpeed(v), T.vehicle.getRouteIndex(v) + (l[0] == ":"), mv[v]))
        rows.sort(key=lambda r: r[:2]); a, k = np.array([r[0] for r in rows], np.int32), np.array([r[3] for r in rows], np.int32); p, s = np.array([-r[1] for r in rows], np.float64), np.array([r[2] for r in rows], np.float64); m = np.array([r[4] for r in rows], np.uint64)
        L.tl_load(w.p, w.slot, cfg.get("phases", 6), t, len(rows), ptr(a), ptr(k), ptr(p), ptr(s), ptr(m))
        if par is None: L.tl_want(w.p, ptr(want))
        else: L.tl_share(w.p, ptr(share)); L.tl_rule_want(w.p, ptr(par), ptr(want))
        L.tl_sig(w.p, ptr(sig))
        for j, i in enumerate(J): T.trafficlight.setRedYellowGreenState(i, b"".join(sig[j]).decode())
        T.simulationStep(); L.tl_request(w.p, ptr(want))
    T.close()
class Watch:
    """What cameras at the lights could keep about the cars they see, for the lookahead: how long a car has stood, when it entered the junction it is on, how many cars came in and where they turned"""
    def __init__(s, lay, b): s.b, s.R = b, b.rec[0]; s.car = {}; s.app = {int(l): 4 * j + a for j, row in enumerate(s.R["road"][:lay.nx * lay.ny]) for a, l in enumerate(row)}; s.entry = {int(l): i for i, l in enumerate(s.R["entry"][:int(s.R["ne"])])}; s.came = [[] for _ in s.entry]; s.turned = np.tile(np.array([2., 16., 2.]), (4 * lay.nx * lay.ny, 1))   # 20 cars' worth of a first guess: 10% right, 10% left
    def see(s, t, name, l, v, k, moves):
        """seconds stood, second it entered the junction, second it passed the place where left turns wait"""
        inside = bool(s.R["in"][l]); c = s.car.get(name)
        if c is None:
            c = s.car[name] = [l, 0, NEVER, NEVER, l]
            if l in s.entry: s.came[s.entry[l]].append(t)
        if l != c[0]:
            was = c[0]; c[0] = l; wasin = bool(s.R["in"][was])
            if not wasin and was in s.app and k: s.turned[s.app[was], (moves >> (2 * (k - 1))) & 3] += 1
            if inside: c[2], c[3] = (c[2], t - 1) if wasin else (t - 1, t - 1)
            else: c[2] = c[3] = NEVER
        c[1] = c[1] + 1 if v <= .1 else 0
        return c[1], c[2], c[3]
    def rate(s, t):
        """cars per second on every way in, from the last ten minutes"""
        n = np.array([sum(x > t - 600 for x in c) for c in s.came]); return np.tile((n + 30.) / (min(t, 600) + 300.), (3, 1)).astype(np.float32)
    def share(s): x = s.turned / s.turned.sum(1, keepdims=True); return x[:, [2, 0]].astype(np.float32).ravel().copy()
NEVER = 2 ** 31 - 1
def reach(lay):
    """seconds to look ahead: half a minute plus the drive along an average street"""
    return int(30 + float(np.mean([*np.asarray(lay.ew).ravel(), *np.asarray(lay.ns).ravel()])) / 13.89)
def drive_ahead(cmd, lay, path, cars, drivers, how, seed):
    """the network proposes, a quick simulation of every close choice decides. how: K, H, margin. It sees what the network sees, plus the cars' exact places, and guesses the rest"""
    import libsumo as T; torch.set_num_threads(1); net, cfg = load(path); net.push(); b = base(lay.nx, lay.ny); J = b.junctions; w = World(); w.net(lay); A, B = World(), World(); [L.tl_scratch(x.p) for x in (A, B)]; L.tl_dark(w.p); L.tl_slow(0.); K, H, margin = how; H = H or reach(lay)
    sig = np.zeros((len(J), 12), "S1"); want = np.zeros(16, np.uint8); mv = {c[0]: b.moves(c[2]) for c in cars}; W = Watch(lay, b); rnd = C.c_uint64(seed * 7 + 1); count = (C.c_int64 * 4)(); T.start(cmd); used = 0.
    for t in range(3600):
        rows = []
        for v in T.vehicle.getIDList(): l = T.vehicle.getLaneID(v); s = T.vehicle.getSpeed(v); k = T.vehicle.getRouteIndex(v) + (l[0] == ":"); l = int(b.L[l]); rows.append((l, -T.vehicle.getLanePosition(v), s, k, mv[v], *W.see(t, v, l, s, k, int(mv[v]))))
        rows.sort(key=lambda r: r[:2]); a, k, wa, i1, i2 = (np.array([r[i] for r in rows], np.int32) for i in (0, 3, 5, 6, 7)); p, s = np.array([-r[1] for r in rows], np.float64), np.array([r[2] for r in rows], np.float64); m = np.array([r[4] for r in rows], np.uint64); z = time.time()
        L.tl_load(w.p, w.slot, cfg.get("phases", 6), t, len(rows), ptr(a), ptr(k), ptr(p), ptr(s), ptr(m)); sh, ra = W.share(), W.rate(t); L.tl_share(w.p, ptr(sh)); L.tl_rebuild(w.p, drivers[0], len(rows), ptr(wa), ptr(i1), ptr(i2), ptr(sig))
        look = Look(margin, 1., K, H, 1, 1 << 30, drivers[1], ptr(ra), 0, 0, 0); L.tl_ahead_want(w.p, A.p, B.p, C.addressof(look), C.addressof(rnd), ptr(want), C.addressof(count)); L.tl_sig(w.p, ptr(sig)); used += time.time() - z
        for j, i in enumerate(J): T.trafficlight.setRedYellowGreenState(i, b"".join(sig[j]).decode())
        T.simulationStep(); L.tl_request(w.p, ptr(want))
    T.close(); return used
def plan_runs(lay, plan, horizon=3600):
    """what a fixed plan shows under the light rules, as (state, seconds) per light. A plan with parts changes at the moments it lists."""
    w = World().given(lay, []); nj = w.nj; sig = np.zeros((horizon, nj, 12), "S1"); want = np.zeros(16, np.uint8); Q = [{k: np.array(p[k], np.int32) for k in ("greens", "dur", "offset")} for p in plan.get("parts", [plan])]; at = plan.get("at", [])
    for t in range(horizon):
        q = Q[sum(t >= x for x in at)]; L.tl_sig(w.p, sig[t].ctypes.data)
        for j in range(nj):
            x = (t + 1 + q["offset"][j]) % q["dur"][j].sum(); k = 0
            while x >= q["dur"][j][k]: x -= q["dur"][j][k]; k += 1
            want[j] = q["greens"][j][k]
        L.tl_request(w.p, ptr(want))
    out = []
    for j in range(nj):
        r = []
        for t in range(horizon):
            s = b"".join(sig[t, j]).decode()
            if r and r[-1][0] == s: r[-1][1] += 1
            else: r.append([s, 1])
        out.append(r)
    return out
def one(a):
    who, lay, demand, cars, drivers, seed, xml, share = a
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); net = Path(xml) if xml else write_net(lay, d / "n.net.xml"); J = base(lay.nx, lay.ny).junctions; add = []
        (d / "r.xml").write_text(f'<routes>\n<vType id="car" accel="2.6" decel="4.5" sigma="{drivers[0]:g}" speedDev="{drivers[1]:g}" length="5" minGap="2.5" maxSpeed="13.89"/>\n' + "".join(f'<vehicle id="{c[0]}" type="car" depart="{c[1]}" departLane="best" departSpeed="max"><route edges="{" ".join(c[2])}"/></vehicle>\n' for c in cars) + "</routes>\n")
        key = f"{lay.name} {demand} {'perfect' if drivers == PERFECT else 'imperfect'}"; live = who.endswith(".pt") or os.path.basename(who).startswith("rules"); how = None
        if who.startswith("ahead="): how, who = who[6:].split("@"); how = eval(how)
        if not live:
            if who == "actuated": body = [f'<tlLogic id="{j}" type="actuated" programID="p" offset="0">' + "".join(f'<phase duration="{u}" minDur="{lo}" maxDur="{hi}" state="{s}"/>' for s, u, lo, hi in PROG) + "</tlLogic>\n" for j in J]
            else: plan = json.load(open(who))[key]; body = [f'<tlLogic id="{j}" type="static" programID="p" offset="0">' + "".join(f'<phase duration="{n}" state="{s}"/>' for s, n in row) + "</tlLogic>\n" for j, row in zip(J, plan_runs(lay, plan))]
            (d / "a.xml").write_text("<additional>\n" + "".join(body) + "</additional>\n"); add = ["-a", str(d / "a.xml")]
        cmd = [binary("sumo"), "-n", str(net), "-r", str(d / "r.xml"), "--begin", "0", "--end", "3600", "--seed", str(seed), "--time-to-teleport", "-1", "--no-step-log", "true", "--duration-log.disable", "true", "--no-warnings", "true", "--collision-output", str(d / "c.xml"), "--tripinfo-output", str(d / "t.xml"), "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true", *add]
        used = 0.
        if how: used = drive_ahead(cmd, lay, who, cars, drivers, how, seed)
        elif live: drive(cmd, lay, who, cars, None if who.endswith(".pt") else json.load(open(who))[key]["par"], share)
        else: subprocess.run(cmd, check=True, capture_output=True)
        r = ET.parse(d / "t.xml").getroot().findall("tripinfo"); loss = np.array([float(t.get("timeLoss")) + float(t.get("departDelay")) for t in r]); un = sum(float(t.get("arrival")) < 0 for t in r); crash = (d / "c.xml").read_text().count("<collision ") if (d / "c.xml").exists() else 0
        assert len(r) == len(cars), (len(r), len(cars)); return *stats(loss), un, len(cars), crash, used
if __name__ == "__main__":
    from multiprocessing import get_context
    what, seeds, W = sys.argv[1], eval(sys.argv[2]), sys.argv[3:]; seeds = list(seeds); scale = float(os.environ.get("SCALE", 1)); drv = [tuple(float(x) for x in q.split(",")) for q in os.environ.get("DRV", "0,0;0.5,0.1").split(";")]; jobs = []; t = time.time(); T = []
    if what in ("turns", "straight", "many"):
        s = dict(turns=.1, straight=0., many=.2)[what]
        for dr in drv:
            for n in (int(x) for x in os.environ.get("GRIDS", "2,3").split(",")):
                for dm in DEMANDS: T.append((f"{n}x{n} {dm:8s} {'perfect' if dr == PERFECT else 'imperfect':9s}", [(grid(n, n), dm, project_cars(n, dm, s, s, k, scale), dr, k, os.path.join(HERE, f"nets/{n}x{n}.net.xml"), shares(n, n, s, s)) for k in seeds]))
    else:
        for x in json.load(open(what)):
            lay = Layout(x["nx"], x["ny"], np.array(x["ew"], float), np.array(x["ns"], float), x["name"])
            for dr in drv:
                for dm in ("balanced", "rush_ew"): q = Setting(lay, rates(lay.nx, lay.ny, dm, scale), shares(lay.nx, lay.ny, float(os.environ.get("PL", .1)), float(os.environ.get("PR", .1))), PERFECT); T.append((f"{x['name']:18s} {dm:8s} {'perfect' if dr == PERFECT else 'imperfect':9s}", [(lay, dm, hour(q, k), dr, k, "", q.share) for k in seeds]))
    with get_context("spawn").Pool(int(os.environ.get("NP", 4)), maxtasksperchild=8) as p: r = p.map(one, [(w, *j) for w in W for _, js in T for j in js], chunksize=1)
    r = np.array(r).reshape(len(W), len(T), len(seeds), 6)
    for w, x in zip(W, r):
        name = w.split('/')[-1] if not w.startswith('ahead=') else w.split('/')[-1] + ' ' + w.split('@')[0]
        for (n, _), y in zip(T, x): print(f"SUMO {what.split('/')[-1]} x{scale:g} seeds {seeds[0]}-{seeds[-1]} | {n} | {name:24s} mean {y[:, 0].mean():.2f} p95 {y[:, 1].mean():.1f} unfinished {int(y[:, 2].sum())}/{int(y[:, 3].sum())} collisions {int(y[:, 4].sum())} | " + (f"{y[:, 5].mean():.0f} s of computing per hour | " if y[:, 5].any() else "") + " ".join(f"{v:.1f}" for v in y[:, 0]), flush=True)
        print(f"SUMO {what.split('/')[-1]} x{scale:g} | all | {name:24s} geometric mean {np.exp(np.log(x[..., 0].mean(1)).mean()):.2f} p95 {np.exp(np.log(x[..., 1].mean(1)).mean()):.1f} {time.time() - t:.0f}s", flush=True)
