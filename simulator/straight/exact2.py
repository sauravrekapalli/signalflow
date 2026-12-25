# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Train an approach network on the simulated effect of single decisions, version 2.

As exact.py, with three changes. Examples are thinned, so they come from many more hours of traffic. Every example draws its own coming
arrivals, so examples do not share their luck. And each grid has its own horizon.
"""
import os; os.environ.setdefault("VECLIB", "roll9.so")
from fresh import *
def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="x2"); a("--init", required=True); a("--which", default="final"); a("--hidden", type=int, nargs="+"); a("--N", default="2,3"); a("--share", type=float, nargs="+", default=[1., 1.]); a("--H", type=int, nargs="+", default=[60, 90]); a("--demand", default="balanced,rush_ew,shifting")
    a("--iters", type=int, default=20); a("--n", type=float, default=100e3); a("--p", type=float, default=.15); a("--eps", type=float, default=.02); a("--focus", type=float, nargs=3, default=[-2.5, 3.5, .1]); a("--keep", type=int, default=10)
    a("--passes", type=float, default=2.); a("--batch", type=int, default=2048); a("--lr", type=float, default=6e-4); a("--lr_end", type=float, default=5e-5); a("--wd", type=float, default=0.); a("--ema", type=float, default=.998); a("--warm", type=float, default=5.)
    a("--threads", type=int, default=4); a("--dev", type=int, default=64); a("--dev3", type=int, default=24); a("--seed", type=int, default=0); a("--final", type=int, default=1); a("--speeds", type=int, default=-1)
    c = p.parse_args(); torch.set_num_threads(c.threads); torch.manual_seed(c.seed); rng = np.random.default_rng(88_000 + c.seed); pool = ThreadPoolExecutor(c.threads)
    d = torch.load(c.init, weights_only=False); cfg = {**vars(base_args([])), **d["cfg"]}
    if c.speeds >= 0: d["cfg"]["speeds"] = cfg["speeds"] = c.speeds
    net = make_net(argparse.Namespace(**cfg)); net.load_state_dict(widen(net, d[c.which])); act, params = actor(net); dem = c.demand.split(","); Ns = [int(x) for x in c.N.split(",")]
    col = [Fresh(N, dem, 48, rng, net.n.obs_dim) for N in Ns]; avg = [q.detach().clone() for q in params]; opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=c.wd); buf = []; hist = []; t0 = time.time(); hours = 0.; steps = 0
    kinds = {"perfect ": (0., 0.), "imperfect ": DRIVERS} if DRIVERS[0] and MIX < 1 else {"": DRIVERS}   # score both kinds of drivers if both are trained on
    def dev(it, extra=""):
        push(net); r = {}
        for N in Ns:
            lib.fs_geometry(N)
            for k, dr in kinds.items():
                for x in dem: r[f"{k}{x}{N}"] = score(pool, N, x, range(2000, 2000 + (c.dev if N == 2 else c.dev3)), dr)[:, :2].mean(0)
        hist.append(dict(it=it, sec=time.time() - t0, **{k: [float(y) for y in x] for k, x in r.items()})); print(f"{c.name} it={it} " + " | ".join(f"{k or 'dev'} " + " ".join(f"{x[0]:.3f}/{x[1]:.2f}" for n, x in r.items() if n.startswith(k)) + f" mean={np.mean([x[0] for n, x in r.items() if n.startswith(k)]):.3f}" for k in kinds) + f" {extra} {time.time()-t0:.0f}s", flush=True)
    dev(0)
    for it in range(1, c.iters + 1):
        t = time.time(); new = []; frac = (it - 1) / max(1, c.iters - 1); lr = c.lr * (c.lr_end / c.lr) ** frac
        for k, s, H in zip(col, c.share, c.H):
            o, g, e, _, _ = k.collect(pool, c.n * s, c.p, c.eps, H, focus=tuple(c.focus), half=True); w = np.zeros(len(g), np.float32); hours += len(g) * 2 * H / 3600
            for q in range(len(dem)): m = e == q; w[m] = np.abs(g[m]) / np.abs(g[m]).mean()
            new.append((torch.from_numpy(o), torch.from_numpy((g > 0).astype(np.float32)), torch.from_numpy(w)))
        tc = time.time() - t; t = time.time(); buf.append([torch.cat(x) for x in zip(*new)]); buf = buf[-c.keep:]; sizes = np.array([len(b[1]) for b in buf]); off = np.concatenate([[0], sizes.cumsum()]); L = []
        for g in opt.param_groups: g["lr"] = lr
        left = c.passes
        while left > 0:
            order = torch.randperm(int(off[-1]))[:int(min(1., left) * off[-1])].numpy(); left -= 1
            for s in range(0, len(order) - c.batch + 1, c.batch):
                ix = np.sort(order[s:s + c.batch]); cut = np.searchsorted(ix, off); part = [torch.from_numpy(ix[cut[i]:cut[i + 1]] - off[i]) for i in range(len(buf))]; O, Y, W = (torch.cat([b[f][q] for b, q in zip(buf, part)]) for f in range(3))
                loss = (F.binary_cross_entropy_with_logits(act(O.float()), Y, reduction="none") * W).mean(); opt.zero_grad(); loss.backward(); opt.step(); L.append(float(loss.detach()))
                steps += 1; share = max(1 - c.ema, c.warm / (c.warm + steps))   # the average starts short and grows, so it does not hold back the first rounds. --warm 0: it starts from the given network
                with torch.no_grad():
                    for q, r in zip(avg, params): q.lerp_(r, share)
        live = [q.detach().clone() for q in params]   # drive, score and save with the running average of the weights
        with torch.no_grad():
            for q, r in zip(params, avg): q.copy_(r)
        dev(it, f"loss={np.mean(L):.4f} n={off[-1]} branch hours={hours:.0f} collect={tc:.0f}s fit={time.time()-t:.0f}s"); torch.save(dict(cfg={**d["cfg"], "exact": vars(c)}, final=net.state_dict(), hist=hist), f"runs/{c.name}.pt")
        if it < c.iters:
            with torch.no_grad():
                for q, r in zip(params, live): q.copy_(r)
    if c.final:

        for N in Ns:
            lib.fs_geometry(N)
            for k, dr in kinds.items(): print("DONE", c.name, k + f"{N}x{N}", " ".join(f"{x} %.3f/%.2f" % tuple(score(pool, N, x, range(100, 110), dr)[:, :2].mean(0)) for x in dem), flush=True)
    else: print("DONE", c.name)
if __name__ == "__main__": main()
