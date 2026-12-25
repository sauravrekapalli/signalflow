# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Train on simulated comparisons: at sampled moments the serious choices of one light are simulated for H seconds with the same new traffic, and the network learns to prefer the cheaper one."""
import argparse; from env import *
from torch.nn import functional as F
PAIRS = [(i, j) for i in range(6) for j in range(i)]; PI = torch.tensor([i for i, _ in PAIRS]); PJ = torch.tensor([j for _, j in PAIRS])
def args(argv=None):
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="cmp"); a("--init", required=True); a("--n", type=float, default=60e3); a("--h", type=float, default=1.); a("--project", type=float, default=.4); a("--straight", type=float, default=.2); a("--phases", type=int, default=0)
    a("--iters", type=int, default=30); a("--p", type=float, default=.12); a("--plo", type=float, default=.1); a("--margin", type=float, default=3.); a("--eps", type=float, default=.02); a("--keep", type=int, default=10); a("--passes", type=float, default=2.); a("--batch", type=int, default=2048); a("--lr", type=float, default=6e-4); a("--lr_end", type=float, default=4e-5); a("--wd", type=float, default=0.); a("--ema", type=float, default=.998)
    a("--envs", type=int, default=64); a("--threads", type=int, default=4); a("--seed", type=int, default=0); a("--every", type=int, default=2); a("--minutes", type=float, default=1e9); a("--cool", type=int, default=1); a("--first", type=float, default=0.); a("--resume", type=int, default=0); a("--old", default=""); a("--save", default=""); a("--wide", type=int, nargs=2); a("--slow", type=float, default=0., help="a second lost counts 1 + SLOW x (seconds this car has lost so far)")
    return p.parse_args(argv)
def horizon(lay, k=1.):
    """seconds a comparison looks ahead: 60 on the project's 2x2, 90 on its 3x3"""
    cross = float(np.mean([*(np.asarray(lay.ew)[:, 1:].sum(1)), *(np.asarray(lay.ns)[:, 1:].sum(1))])) / 13.89; return int(k * min(120, max(60, 30 + 1.4 * cross)))
class Collector:
    def __init__(s, c, rng): s.c, s.rng = c, rng; s.W = [World() for _ in range(c.envs)]; s.q = [None] * c.envs; s.cap = 3000; s.ob = np.zeros((c.envs, s.cap, OBS), np.uint16); s.ph = np.zeros((c.envs, s.cap), np.uint8); s.co = np.zeros((c.envs, s.cap, 6), np.float32); s.ex = np.zeros((c.envs, s.cap, 240), np.uint16) if getattr(c, 'extra', 0) else None; s.seed = [C.c_uint64(int(rng.integers(1 << 62))) for _ in range(c.envs)]; s.tl = threading.local(); s.started = False; s.sim = 0.
    def new(s, i): s.q[i] = random_setting(s.rng, s.c.project, s.c.straight); s.W[i].random(s.q[i], int(s.rng.integers(1 << 62)), s.c.phases)
    def run(s, i, secs, p):
        if not hasattr(s.tl, "a"): s.tl.a, s.tl.b = World(), World(); [L.tl_scratch(x.p) for x in (s.tl.a, s.tl.b)]
        q, c = s.q[i], s.c; H = horizon(q.lay, c.h); n = L.tl_compare(s.W[i].p, s.tl.a.p, s.tl.b.p, secs, p * 4 / (q.lay.nx * q.lay.ny), c.plo, c.margin, c.eps, H, ptr(q.rate), 3300, q.drivers[1], C.addressof(s.seed[i]), s.cap, ptr(s.ob[i]), ptr(s.ph[i]), ptr(s.co[i]), None if s.ex is None else ptr(s.ex[i])); s.sim += n * 3.3 * H / 3600; return n
    def collect(s, pool, want):
        out = []; got = 0; k = 0
        if not s.started:
            for i in range(s.c.envs): s.new(i)
            list(pool.map(lambda i: s.run(i, i * 3600 // s.c.envs, 0.), range(s.c.envs))); s.started = True
        while got < want:
            n = list(pool.map(lambda i: s.run(i, 300, s.c.p), range(s.c.envs))); assert max(n) < s.cap; got += sum(n); out += [(s.ob[i, :m].copy(), s.ph[i, :m].copy(), s.co[i, :m].copy(), np.full(m, k * s.c.envs + i, np.int32), *([] if s.ex is None else [s.ex[i, :m].copy()])) for i, m in enumerate(n)]; k += 1
            for i in range(s.c.envs):
                if L.tl_time(s.W[i].p) >= 3600: s.new(i)
        return [np.concatenate(x) for x in zip(*out)]
def prepare(o, ph, co, grp):
    d = co[:, PI] - co[:, PJ]; ok = ~np.isnan(d); d = np.where(ok, d, 0).astype(np.float32); d /= np.maximum((~np.isnan(co)).sum(1) - 1, 1)[:, None]; a = np.abs(d).sum(1); n = np.bincount(grp); m = np.bincount(grp, a) / np.maximum(n, 1); d /= (m[grp] + .1 * a.mean())[:, None]   # every hour counts about the same
    d /= np.abs(d).sum(1).mean(); return torch.from_numpy(o.view(np.float16)), torch.from_numpy(ph.astype(np.int64)), torch.from_numpy(d)
def loss_of(net, O, PH, DD, t=1.): z = net.logits(O.float(), PH) / t; return (DD.abs() * F.softplus(torch.sign(DD) * (z[:, PI] - z[:, PJ]))).sum(1).mean()
def train(c):
    torch.set_num_threads(c.threads); torch.manual_seed(c.seed); pool = ThreadPoolExecutor(c.threads); ck = torch.load(c.init, weights_only=False); cfg = ck["cfg"]; c.phases = c.phases or cfg.get("phases", 6); L.tl_inputs(int(cfg.get("signals", 1))); L.tl_slow(c.slow); net = Net(tuple(cfg["hidden"]), cfg["hold"]); net.load_state_dict(ck["net"])
    if c.wide: net = widen(net, *c.wide); cfg = {**cfg, "hidden": list(net.hidden)}
    pr = list(net.a.parameters()); opt = torch.optim.AdamW(pr, lr=c.lr, weight_decay=c.wd); buf = []; t0 = time.time(); steps = 0; hist = []; avg = None; it0 = 0; state = f"runs/{c.name}.state"; file = lambda i: f"{c.save or 'runs'}/{c.name}-{i:02d}.npz"; keep = lambda b: b[-c.keep:]
    if c.resume and os.path.exists(state):   # go on after the last finished round
        s = torch.load(state, weights_only=False); net.load_state_dict(s["live"]); net.hold = s["hold"]; opt.load_state_dict(s["opt"]); avg, steps, hist, it0, c.margin = s["avg"], s["steps"], s["hist"], s["it"], s["margin"]; cfg = {**cfg, "hold": net.hold}; torch.manual_seed(c.seed + 1000 * it0)
        for i in range(max(1, it0 - c.keep + 1), it0 + 1):
            if os.path.exists(file(i)): z = np.load(file(i)); buf.append(prepare(z["ob"], z["ph"], z["co"], z["grp"]))
        print(f"{c.name} goes on after round {it0}", flush=True)
    if c.old and not it0: import glob; buf = [prepare(z["ob"], z["ph"], z["co"], z["grp"]) for f in sorted(glob.glob(c.old)) for z in [np.load(f)]]   # comparisons from an earlier run
    rng = np.random.default_rng(99_000 + c.seed + 1000 * it0); col = Collector(c, rng); S = {k: v for k, v in (("turns", suite(hours=8, base_=60_000)), ("straight", suite((0., 0.), 6, 60_000)), ("random", random_suite(48, 777)))}
    def dev(it, extra=""): net.push(); r = {k: score(pool, v, phases=c.phases) for k, v in S.items()}; hist.append(dict(it=it, **{k: {a: b.tolist() for a, b in x.items()} for k, x in r.items()})); print(f"{c.name} it={it} dev " + " ".join(f"{k}={gmean(x):.3f}/{gmean(x, 1):.2f}({int(sum(y[2] for y in x.values()))})" for k, x in r.items()) + f" {extra} {time.time() - t0:.0f}s", flush=True)
    if not it0: dev(0)
    for it in range(it0 + 1, c.iters + 1):
        t = time.time(); fr = (it - 1) / max(1, c.iters - 1); lr = c.lr * (c.lr_end / c.lr) ** fr; net.push(); raw = col.collect(pool, c.first if it == 1 and c.first else c.n); new = prepare(*raw); tc = time.time() - t; t = time.time()
        if c.save or c.resume: os.makedirs(os.path.dirname(file(it)), exist_ok=True); np.savez(file(it), ob=raw[0], ph=raw[1], co=raw[2], grp=raw[3])
        if it == 1 and c.cool:   # PPO's scores are too sure of themselves for this loss. Dividing them all by one number changes no choice
            with torch.no_grad():
                ts_ = [1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24]; ls = [float(np.mean([float(loss_of(net, *(x[s:s + 8192] for x in new), t=q)) for s in range(0, min(len(new[1]), 60000), 8192)])) for q in ts_]; k = ts_[int(np.argmin(ls))]; net.a.o.weight /= k; net.hold /= k; c.margin /= k; cfg = {**cfg, "hold": net.hold}; print(f"scores divided by {k}, loss {ls[0]:.4f} -> {min(ls):.4f}", flush=True)
        if avg is None: avg = [q.detach().clone() for q in pr]
        with torch.no_grad(): fresh_ = float(np.mean([float(loss_of(net, *(x[s:s + 8192] for x in new))) for s in range(0, len(new[1]), 8192)]))   # on comparisons it has not seen
        buf = keep(buf + [new]); off = np.concatenate([[0], np.cumsum([len(b[1]) for b in buf])]); Ls = []; left = c.passes
        for g in opt.param_groups: g["lr"] = lr
        while left > 0:
            order = torch.randperm(int(off[-1]))[:int(min(1., left) * off[-1])].numpy(); left -= 1
            for s in range(0, len(order) - c.batch + 1, c.batch):
                ix = np.sort(order[s:s + c.batch]); cut = np.searchsorted(ix, off); part = [torch.from_numpy(ix[cut[i]:cut[i + 1]] - off[i]) for i in range(len(buf))]; loss = loss_of(net, *(torch.cat([b[f][q] for b, q in zip(buf, part)]) for f in range(3))); opt.zero_grad(); loss.backward(); opt.step(); Ls.append(float(loss.detach())); steps += 1; share = max(1 - c.ema, 5 / (5 + steps))
                with torch.no_grad():
                    for q, r in zip(avg, pr): q.lerp_(r, share)
        live = {k: v.clone() for k, v in net.state_dict().items()}
        with torch.no_grad():
            for q, r in zip(pr, avg): q.copy_(r)
        last = it == c.iters or time.time() - t0 > c.minutes * 60; info = f"loss={np.mean(Ls):.4f} unseen={fresh_:.4f} n={off[-1]} collect={tc:.0f}s fit={time.time() - t:.0f}s"
        if it % c.every == 0 or last: dev(it, info)
        else: print(f"{c.name} it={it} {info} {time.time() - t0:.0f}s", flush=True)
        torch.save(dict(cfg={**cfg, "compare": vars(c)}, net=net.state_dict(), hist=hist), f"runs/{c.name}.pt")
        if c.resume:
            torch.save(dict(live=live, hold=net.hold, opt=opt.state_dict(), avg=avg, steps=steps, hist=hist, it=it, margin=c.margin), state + ".new"); os.replace(state + ".new", state)
            if it > c.keep and os.path.exists(file(it - c.keep)) and not c.save: os.remove(file(it - c.keep))
        if last: break
        net.load_state_dict(live)
    print("DONE", c.name, flush=True)
if __name__ == "__main__": train(args())
