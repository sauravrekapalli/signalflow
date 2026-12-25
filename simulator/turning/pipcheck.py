# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""The fast copy against the SUMO that the project installs, trip by trip: random layouts, random traffic with turning cars, perfect drivers, light programs with all six greens. pipcheck.py [HOURS]"""
from sumo_eval import *
def trips(q, cars, plan, d):
    net = write_net(q.lay, d / "n.net.xml"); J = base(q.lay.nx, q.lay.ny).junctions
    (d / "r.xml").write_text('<routes>\n<vType id="car" accel="2.6" decel="4.5" sigma="0" speedDev="0" length="5" minGap="2.5" maxSpeed="13.89"/>\n' + "".join(f'<vehicle id="{c[0]}" type="car" depart="{c[1]}" departLane="best" departSpeed="max"><route edges="{" ".join(c[2])}"/></vehicle>\n' for c in cars) + "</routes>\n")
    (d / "a.xml").write_text("<additional>\n" + "".join(f'<tlLogic id="{j}" type="static" programID="p" offset="0">' + "".join(f'<phase duration="{n}" state="{s}"/>' for s, n in row) + "</tlLogic>\n" for j, row in zip(J, plan_runs(q.lay, plan.data()))) + "</additional>\n")
    subprocess.run([binary("sumo"), "-n", str(net), "-r", str(d / "r.xml"), "-a", str(d / "a.xml"), "--begin", "0", "--end", "3600", "--time-to-teleport", "-1", "--no-step-log", "true", "--duration-log.disable", "true", "--no-warnings", "true", "--tripinfo-output", str(d / "t.xml"), "--tripinfo-output.write-unfinished", "true", "--collision-output", str(d / "c.xml")], check=True, capture_output=True); crash = (d / "c.xml").read_text().count("<collision ")
    return crash, {t.get("id"): float(t.get("timeLoss")) + float(t.get("departDelay")) for t in ET.parse(d / "t.xml").getroot().findall("tripinfo")}
if __name__ == "__main__":
    from plans import *; rng = np.random.default_rng(12); n = bad = 0; worst = 0.; big = 0
    for h in range(int(sys.argv[1]) if len(sys.argv) > 1 else 6):
        while True:
            q = random_setting(rng, project=0.); q.drivers = PERFECT; q.lay = round_(q.lay)
            if q.lay.nx * q.lay.ny <= 9: break
        while True:
            p = first(rng, q.lay.nx, q.lay.ny, False)
            if p.fine(): break
        cars = hour(q, h); w = World().given(q.lay, cars); drive(p)(w); o = np.full(20000, np.nan, np.float32); L.tl_result(w.p, ptr(o))
        with tempfile.TemporaryDirectory() as d: crash, s = trips(q, cars, p, Path(d))
        b = base(q.lay.nx, q.lay.ny); by = {e: [] for e in b.entries}; [by[c[2][0] + "_0"].append(c[0]) for c in cars]; ids = [i for e in b.entries for i in by[e]]; f = {i: float(o[k]) for k, i in enumerate(ids)}; diff = np.array([abs(f[i] - v) for i, v in s.items()]); n += len(diff); bad += int((diff > .02).sum()); worst = max(worst, float(diff.max())); print(f"{q.lay.nx}x{q.lay.ny} {q.name:26s} {len(diff)} trips, {int((diff > .02).sum())} differ by more than 0.02 s, largest {diff.max():.4f} s, {crash} collisions in SUMO, mean delay {np.mean(list(s.values())):.2f} against {np.mean([f[i] for i in s]):.2f}", flush=True)
    print(f"{n} trips, {bad} differ"); sys.exit(bad > .002 * n)
