# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Train an approach network on the simulated effect of single decisions.

At an open decision the simulator is branched: the light leaves its green now, or holds; every light then follows the current policy for H
seconds under the same arrivals. G is the time loss saved by leaving (all lights). The network learns "leave" or "hold", each example
weighted by |G|. With one noisy future per state the best answer is still the sign of the average G, so states matter more than futures.
"""
import os, sys, time, json, argparse, ctypes as C
os.environ["VECLIB"] = os.environ.get("VECLIB", "roll9.so"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from torch.nn import functional as F
from rolltest3 import lib, P, I
from vecenv2 import Vec, fast_departures, DRIVERS, MIX
from fs import departures
from ppo2 import make_net, args as base_args
lib.roll_focus.argtypes = [P, I, C.c_double, C.c_double, I, C.c_double, P, I, P, P, C.c_double, C.c_double, C.c_double, P]; lib.roll_focus.restype = I
KEEP = []
lib.net4_set.argtypes = [I, I] + [P] * 7; lib.net5_set.argtypes = [I] * 3 + [P] * 7; lib.roll_mode.argtypes = [I]
def widen(net, state):
    """Weights of a network without speed inputs, for one that has them. The new inputs start at zero, so the answers stay the same."""
    mine = net.state_dict(); out = {}
    for k, v in state.items():
        out[k] = v
        if v.shape != mine[k].shape: out[k] = torch.zeros_like(mine[k]); out[k][:, :v.shape[1]] = v
    return out
def actor(net):
    """The function the C code computes, "leave this green", with its parameters."""
    if not hasattr(net, "n"): return net.a, list(net.a.parameters())
    n = net.n
    def leave(x): z = n.policy_head(n.actor(x)); return (z[:, 1] - z[:, 0]) * (x[:, 0] - x[:, 1])
    return leave, list(n.actor.parameters()) + list(n.policy_head.parameters())
def push(net):
    """Hand the actor's weights to the C code."""
    if hasattr(net, "n"):
        e, h, p = net.n.actor.encoder, net.n.actor.head, net.n.policy_head.weight; f = lambda x: np.ascontiguousarray(x.detach().numpy(), np.float32)
        a = [f(e[0].weight.T), f(e[0].bias), f(e[2].weight.T), f(e[2].bias), f(h[0].weight.T), f(h[0].bias), f(p[1] - p[0])]
        if net.n.actor.neighbor_cells: lib.roll_mode(5); lib.roll_speeds((a[0].shape[0] - 81) // 29); lib.net5_set(int(isinstance(e[1], torch.nn.ReLU)), a[0].shape[1], a[4].shape[1], *[x.ctypes.data for x in a]); return
        assert isinstance(e[1], torch.nn.Tanh); lib.roll_mode(4); lib.net4_set(a[0].shape[1], a[4].shape[1], *[x.ctypes.data for x in a]); return
    s = net.state_dict(); w = lambda k: np.ascontiguousarray(s[k + ".weight"].numpy().T, np.float32); b = lambda k: np.ascontiguousarray(s[k + ".bias"].numpy(), np.float32)
    a = [w("a.enc.0"), b("a.enc.0"), w("a.enc.2"), b("a.enc.2"), w("a.head.0"), b("a.head.0"), w("a.head.2")]
    lib.net3_free(); lib.net3_set(lib.fs_fd(), lib.fs_fa(), a[0].shape[1], a[4].shape[1], 6, *[x.ctypes.data for x in a], float(s["a.head.2.bias"][0]))
def score(pool, N, demand, seeds, drivers=DRIVERS):
    """Greedy policy, whole episodes in C. Returns mean and p95 per seed."""
    v = Vec(N, len(seeds), 1, 0); sz = lib.fs_size(); rate = np.zeros(4 * N, np.float32); out = np.zeros((len(seeds), 3))
    for i, s in enumerate(seeds): v.reset(i, *departures(N, demand, s), drivers=drivers)
    list(pool.map(lambda i: lib.roll_episode(C.byref(v.buf, sz * i), 1, 0, 0, rate.ctypes.data, 3300, 1., 1, 0., out[i].ctypes.data), range(len(seeds))))
    return np.array([v.result(i) for i in range(len(seeds))])
class Collector:
    def __init__(self, N, demands, envs, rng, cap, dim=0):
        self.N, self.demands, self.envs, self.rng, self.cap = N, demands, envs, rng, cap; lib.fs_geometry(N); self.v = Vec(N, envs, 1, 0); self.dim = dim or lib.fs_dim(); self.sz = lib.fs_size()
        self.ob = np.zeros((envs, cap, self.dim), np.float32); self.g = np.zeros((envs, cap), np.float32); self.pr = np.zeros((envs, cap), np.float32); self.focus = (-1e9, 1e9, 1.); self.seeds = [C.c_uint64(int(rng.integers(1 << 62))) for _ in range(envs)]; self.fresh = True
    def new(self, i): self.v.reset(i, *fast_departures(self.N, self.demands[i % len(self.demands)], self.rng), drivers=DRIVERS if MIX >= 1 or (i // len(self.demands)) % 2 else (0., 0.))   # MIX below 1: every other hour has perfect drivers
    def collect(self, pool, secs, p, eps, H, gamma):
        lib.fs_geometry(self.N); t = np.zeros(self.envs, np.int32)
        run = lambda i, s, p_: lib.roll_focus(C.byref(self.v.buf, self.sz * i), s, p_, eps, H, gamma, C.addressof(self.seeds[i]), self.cap, self.ob[i].ctypes.data, self.g[i].ctypes.data, *self.focus, self.pr[i].ctypes.data)
        if self.fresh:   # spread the environments over the hour
            for i in range(self.envs): self.new(i)
            list(pool.map(lambda i: run(i, (i // len(self.demands)) * len(self.demands) * 3600 // self.envs, 0.), range(self.envs))); self.fresh = False
        out = []; left = secs
        while left > 0:
            s = min(left, 600); n = list(pool.map(lambda i: run(i, s, p), range(self.envs))); left -= s
            out += [(self.ob[i, :k].copy(), self.g[i, :k].copy(), np.full(k, i % len(self.demands)), self.pr[i, :k].copy()) for i, k in enumerate(n)]
            lib.fs_vec_time(self.v.buf, self.envs, t.ctypes.data)
            for i in np.flatnonzero(t >= 3600): self.new(i)
        return [np.concatenate(x) for x in zip(*out)]
def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="exact"); a("--init", default="runs/mix.pt"); a("--which", default="final"); a("--N", default="2"); a("--demand", default="balanced,rush_ew,shifting"); a("--iters", type=int, default=10); a("--envs", type=int, default=48); a("--secs", type=int, default=3600); a("--p", type=float, default=.5)
    a("--eps", type=float, default=.02); a("--H", type=int, default=60); a("--gamma", type=float, default=1.); a("--keep", type=int, default=6); a("--epochs", type=int, default=2); a("--batch", type=int, default=2048); a("--lr", type=float, default=5e-4); a("--lr_end", type=float, default=1e-4); a("--threads", type=int, default=4); a("--dev", type=int, default=64); a("--seed", type=int, default=0); a("--focus", type=float, nargs=3, default=[-2.5, 3.5, .1]); a("--clip", type=float, default=0); a("--wd", type=float, default=0); a("--tth", type=int, default=0); a("--ema", type=float, default=0); a("--envs3", type=int, default=18); a("--dev3", type=int, default=24); a("--net", default="sym"); a("--hidden", type=int, nargs="+", default=[64, 128]); a("--layout", type=int, nargs=5, default=[0, 0, 0, 1, 0])
    c = p.parse_args(); torch.set_num_threads(c.tth or c.threads); torch.manual_seed(c.seed); rng = np.random.default_rng(77_000 + c.seed); pool = ThreadPoolExecutor(c.threads)
    if c.init == "none":   # fresh network: speeds, road ahead, cross streets, flow and future arrivals are the five layout switches
        o = dict(net=c.net, hidden=c.hidden, act="relu" if c.net == "sym" else "tanh", mode=0 if c.net == "sym" else 4, all=0, relative=1, dt=1, demand=c.demand, **dict(zip(("slow", "down", "cross", "flow", "fut"), c.layout)))
        d = dict(cfg={**vars(base_args([])), **o}); net = make_net(argparse.Namespace(**d["cfg"]))
    else: d = torch.load(c.init, weights_only=False); cfg = argparse.Namespace(**{**vars(base_args([])), **d["cfg"]}); net = make_net(cfg); net.load_state_dict(d[c.which])
    act, params = actor(net)
    dem = c.demand.split(","); Ns = [int(x) for x in c.N.split(",")]; col = [Collector(N, dem, c.envs if N == 2 else c.envs3, rng, 3600 if N == 2 else 6000, getattr(getattr(net, 'n', None), 'obs_dim', 0)) for N in Ns]
    for k in col: k.focus = tuple(c.focus)
    avg = [q.detach().clone() for q in params]; opt = torch.optim.AdamW(params, lr=c.lr, weight_decay=c.wd); buf = []; hist = []; best = (1e9, None); t0 = time.time()
    def dev(it, extra=""):
        nonlocal best
        push(net); r = {}
        for N in Ns:
            lib.fs_geometry(N)
            for x in dem: r[f"{x}{N}"] = score(pool, N, x, range(2000, 2000 + (c.dev if N == 2 else c.dev3)))[:, :2].mean(0)
        m = float(np.mean([x[0] for x in r.values()])); hist.append(dict(it=it, sec=time.time() - t0, **{k: [float(y) for y in x] for k, x in r.items()}))
        if m < best[0]: best = (m, {k: q.clone() for k, q in net.state_dict().items()})
        print(f"{c.name} it={it} dev=" + " ".join(f"{x[0]:.3f}/{x[1]:.2f}" for x in r.values()) + f" mean={m:.3f} {extra} {time.time()-t0:.0f}s", flush=True)
    dev(0)
    for it in range(1, c.iters + 1):
        t = time.time(); new = [k.collect(pool, c.secs, c.p, c.eps, c.H, c.gamma) for k in col]; tc = time.time() - t; info = []
        for k, (o, g, e, pr) in enumerate(new):
            w = np.zeros(len(g), np.float32)
            for q in range(len(dem)): s = e == q; x = np.minimum(np.abs(g[s]), c.clip) if c.clip else np.abs(g[s]); w[s] = x / x.mean()
            with torch.no_grad(): z = act(torch.from_numpy(o)).numpy()
            info.append(f"n={len(g)} close={np.mean(pr > c.p * .5):.2f}")
            new[k] = (torch.from_numpy(o), torch.from_numpy((g > 0).astype(np.float32)), torch.from_numpy(w))
        buf.append(tuple(torch.cat(x) for x in zip(*new))); buf = buf[-c.keep:]; O, Y, W = (torch.cat(x) for x in zip(*buf)); n = len(Y); t = time.time(); L = []
        lr = c.lr + (c.lr_end - c.lr) * (it - 1) / max(1, c.iters - 1)
        for q in opt.param_groups: q["lr"] = lr
        for ep in range(c.epochs):
            for ix in torch.randperm(n).split(c.batch):
                loss = (F.binary_cross_entropy_with_logits(act(O[ix]), Y[ix], reduction="none") * W[ix]).mean(); opt.zero_grad(); loss.backward(); opt.step(); L.append(float(loss.detach()))
                if c.ema:
                    with torch.no_grad():
                        for q, r in zip(avg, params): q.lerp_(r, 1 - c.ema)
        if c.ema:   # drive, score and save with the running average of the weights
            live = [q.detach().clone() for q in params]
            with torch.no_grad():
                for q, r in zip(params, avg): q.copy_(r)
        dev(it, f"loss={np.mean(L[-n // c.batch:]):.4f} {' '.join(info)} collect={tc:.0f}s fit={time.time()-t:.0f}s")
        torch.save(dict(cfg={**d["cfg"], "exact": vars(c)}, final=net.state_dict(), best=best[1], hist=hist), f"runs/{c.name}.pt")
        if c.ema and it < c.iters:
            with torch.no_grad():
                for q, r in zip(params, live): q.copy_(r)
    for tag, st in (("final", net.state_dict()), ("best", best[1])):
        net.load_state_dict({k: q.clone() for k, q in st.items()}); push(net)
        for N in Ns: lib.fs_geometry(N); print("DONE", c.name, tag, f"{N}x{N}", " ".join(f"{x} %.3f/%.2f" % tuple(score(pool, N, x, range(100, 110))[:, :2].mean(0)) for x in dem), flush=True)
if __name__ == "__main__": main()
