# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""PPO on the fast copy of the simulator. One process, one thread."""
import argparse, json, os, time, ctypes as C
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
from vecenv2 import Vec, fast_departures, lib
from fs import departures
P = C.c_void_p; I = C.c_int; Dd = C.c_double
lib.fs_vec_can.argtypes = [P, I, I, P, P]; lib.fs_layout.argtypes = [I] * 5
lib.rec_open.argtypes = [I, P, I, P, P, P, P, P, P, P, P]
lib.rec_reward.argtypes = [I, P, Dd, P, P, P]
lib.rec_gae.argtypes = [I, P, P, P, P, P, Dd, P, P]
ptr = lambda a: a.ctypes.data

def lin(i, o, g=2 ** .5):
    l = nn.Linear(i, o); nn.init.orthogonal_(l.weight, g); nn.init.zeros_(l.bias); return l
ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}
def mlp(i, hs, act):
    L = []
    for h in hs: L += [lin(i, h), ACT[act]()]; i = h
    return nn.Sequential(*L), i

class MLP(nn.Module):
    """Separate actor and critic, like the repo's ActorCritic."""
    def __init__(s, dim, hs, act, cdim=None):
        super().__init__(); s.dim = dim; s.a, w = mlp(dim, hs, act); s.c, v = mlp(cdim or dim, hs, act); s.pi = lin(w, 1, .01); s.v = lin(v, 1, 1.)
    def forward(s, x): return s.pi(s.a(x)).squeeze(-1), s.v(s.c(x)).squeeze(-1)
    def logit(s, x): return s.pi(s.a(x)).squeeze(-1)

class Sym(nn.Module):
    """One encoder for all four approaches; the two directions of an axis are summed. The policy reads the first fa numbers of each approach block."""
    class Half(nn.Module):
        def __init__(s, fd, f, hs, act, g):
            super().__init__(); e, h = hs; s.fd, s.f = fd, f
            s.enc = nn.Sequential(lin(f, e), ACT[act](), lin(e, e), ACT[act]()); s.head = nn.Sequential(lin(2 * e + 6, h), ACT[act](), lin(h, 1, g))
        def forward(s, x):
            h = s.enc(x[:, :4 * s.fd].reshape(-1, 4, s.fd)[..., :s.f])
            return s.head(torch.cat([h[:, 0] + h[:, 1], h[:, 2] + h[:, 3], x[:, 4 * s.fd:]], 1)).squeeze(-1)
    def __init__(s, fd, fa, hs, act, chs=None): super().__init__(); s.a = s.Half(fd, fa, hs, act, .01); s.c = s.Half(fd, fd, chs or hs, act, 1.)
    def forward(s, x): return s.a(x), s.c(x)
    def logit(s, x): return s.a(x)

class RepoSym(nn.Module):
    """Input: the repo's 45 numbers and 4 x 29 cells (mode 4). Output: how much it prefers EW to NS, as in the repo."""
    # travel direction d = N, E, S, W. The street an approach comes from starts at the neighbour behind it.
    class Half(nn.Module):
        def __init__(s, hs, act, g):
            super().__init__(); e, h = hs; s.enc = nn.Sequential(lin(29 + 2 + 8, e), ACT[act](), lin(e, e), ACT[act]()); s.head = nn.Sequential(lin(2 * e + 3, h), ACT[act](), lin(h, 1, g))
        def forward(s, x):
            ns = x[:, 0:1]; ew = x[:, 1:2]; n = x.shape[0]
            cells = x[:, 45:].reshape(n, 4, 29); dens = x[:, 4:8].unsqueeze(-1); q = x[:, 8:12].unsqueeze(-1); sig = x[:, 29:45].reshape(n, 4, 4)   # neighbour d: ns, ew, yellow, elapsed
            axis = torch.tensor([0, 1, 0, 1]); mine = torch.stack([sig[..., 0], sig[..., 1]], -1)
            def rel(b):   # neighbour signal seen from each approach's own axis: green for me, green for the others, yellow, elapsed
                own = torch.where(axis == 0, b[..., 0], b[..., 1]); oth = torch.where(axis == 0, b[..., 1], b[..., 0]); return torch.stack([own, oth, b[..., 2], b[..., 3] * 3], -1)
            up = rel(sig[:, [2, 3, 0, 1]]); dn = rel(sig)
            h = s.enc(torch.cat([cells * 1.852, dens, q, up, dn], -1)); a = h[:, 0] + h[:, 2]; b = h[:, 1] + h[:, 3]
            green = ns * a + ew * b; red = ns * b + ew * a
            return s.head(torch.cat([green, red, x[:, 2:4], x[:, 12:13] * 3], 1)).squeeze(-1), ns.squeeze(-1), ew.squeeze(-1)
    def __init__(s, hs, act): super().__init__(); s.a = s.Half(hs, act, .01); s.c = s.Half(hs, act, 1.)
    def logit(s, x): z, ns, ew = s.a(x); return z * (ns - ew)   # leaving NS asks for EW
    def forward(s, x): return s.logit(x), s.c(x)[0]

class Repo(nn.Module):
    """The class that ships in the repo patch, wrapped for this trainer."""
    def __init__(s, hs, act, nb=False, speeds=0):
        super().__init__(); from signalflow import approach_net as an
        s.n = an.ApproachActorCritic(hs, neighbor_cells=nb, lane_speeds=bool(speeds))
        if act != "tanh":
            for body in (s.n.actor, s.n.critic):
                for seq in (body.encoder, body.head):
                    for i, l in enumerate(seq):
                        if isinstance(l, nn.Tanh): seq[i] = ACT[act]()
    def logit(s, x): z = s.n.policy_head(s.n.actor(x)); return z[:, 1] - z[:, 0]
    def forward(s, x): return s.logit(x), s.n.value_head(s.n.critic(x)).squeeze(-1)

class Scale:
    """The repo's ReturnScale with one shared std."""
    def __init__(s, n, gamma): s.g = gamma; s.r = np.zeros(n); s.c, s.m, s.v = 1e-4, 0., 1.
    def __call__(s, rew, clip=10.):
        s.r = s.g * s.r + rew; b = s.r; bm, bv, k = b.mean(), b.var(), b.size
        d = bm - s.m; t = s.c + k; s.v = (s.v * s.c + bv * k + d * d * s.c * k / t) / t; s.m += d * k / t; s.c = t
        x = rew / np.sqrt(s.v + 1e-8); return np.clip(x, -clip, clip) if clip else x

def evaluate(net, N, demand, seeds, dt, mode, relative, own=None):
    n = len(seeds); v = Vec(N, n, dt, mode)
    for i, s in enumerate(seeds): nd, dep = departures(N, demand, s); v.reset(i, nd, dep)
    sw = np.zeros(n * v.nj, np.uint8)
    with torch.no_grad():
        for t in range(3600 // dt):
            idx, ob = v.observe(); sw[:] = 0
            if len(idx):
                a = (net.logit(torch.from_numpy(ob)) > 0).numpy().astype(np.uint8)
                if not relative:
                    lib.fs_vec_phase(v.buf, n, ptr(v.ph)); a = a ^ v.ph[idx]
                sw[idx] = a
            v.step(sw)
    r = np.array([v.result(i) for i in range(n)]); return r

def make_net(c):
    lib.fs_layout(c.slow, c.down, c.cross, c.flow, c.fut); fd, fa, dim = lib.fs_fd(), lib.fs_fa(), lib.fs_dim()
    if c.net == "mlp": return MLP(45 if c.mode == 2 else dim, tuple(c.hidden), c.act)
    if c.net == "sym": return Sym(fd, fa, tuple(c.hidden), c.act, tuple(c.chidden) if c.chidden else None)
    if c.net == "repo": return Repo(tuple(c.hidden), c.act, c.mode == 5, c.speeds)
    if c.net == "reposym": return RepoSym(tuple(c.hidden), c.act)
    raise ValueError(c.net)

def train(c, log=print):
    torch.manual_seed(c.seed); rng = np.random.default_rng(10_000 + c.seed)
    net = make_net(c); opt = torch.optim.Adam(net.parameters(), lr=c.lr, eps=1e-5)
    demands = c.demand.split(','); v = Vec(c.N, c.envs, c.dt, c.mode); A = c.envs * v.nj; T = c.steps
    nbr = None
    if c.nbr:
        g = np.zeros((v.nj, v.nj))
        for a in range(v.nj):
            for b in range(v.nj):
                if abs(a // c.N - b // c.N) + abs(a % c.N - b % c.N) == 1: g[a, b] = c.nbr
        nbr = np.eye(v.nj) + (g if c.nbr <= 1 else 0) if c.nbr <= 1 else np.ones((v.nj, v.nj))
    def newep(i):
        if c.pool: nd, dep = departures(c.N, demands[i % len(demands)], int(rng.integers(c.pool)))
        else: nd, dep = fast_departures(c.N, demands[i % len(demands)], rng)
        v.reset(i, nd, dep)
    for i in range(c.envs): newep(i)
    ep = 3600 // c.dt; clock = np.zeros(c.envs, np.int64)
    sw = np.zeros(A, np.uint8)
    if c.stagger:
        for i in range(c.envs): clock[i] = -(i * ep // c.envs)
        # run each environment forward with random keep/leave so episodes are out of step
        k = ep - ep // c.envs
        for t in range(k):
            idx, ob = v.observe(); sw[:] = 0
            if len(idx): sw[idx] = rng.random(len(idx)) < .2
            v.step(sw); clock += 1
            for i in np.flatnonzero(clock == 0): newep(i)
    cap = int(T * A * (1. if c.all else .85)) + A
    obs = np.zeros((cap, v.dim), np.float32); act = np.zeros(cap, np.uint8); logp = np.zeros(cap, np.float32); val = np.zeros(cap, np.float32)
    can = np.ones(cap, np.uint8); nxt = np.zeros(cap, np.int32); R = np.zeros(cap, np.float32); D = np.zeros(cap, np.float32); ln = np.zeros(cap, np.int32)
    adv = np.zeros(cap, np.float32); use = np.zeros(cap, np.uint8)
    sc = Scale(A, c.gamma); acc = np.zeros(A); disc = np.ones(A); cnt = np.zeros(A, np.int32); last = np.full(A, -1, np.int32)
    done_steps = 0; it = 0; hist = []; best = (1e9, None); t0 = time.time(); n_it = max(1, -(-c.total // (T * c.envs))); waits = []; next_eval = 0
    ema = None
    while done_steps < c.total:
        frac = done_steps / c.total
        lr = c.lr + (c.lr_end - c.lr) * frac if c.lr_end is not None else c.lr
        ent = c.ent + (c.ent_end - c.ent) * frac if c.ent_end is not None else c.ent
        for g in opt.param_groups: g["lr"] = lr
        M = 0; last[:] = -1; acc[:] = 0; disc[:] = 1; cnt[:] = 0
        for t in range(T):
            m = lib.fs_vec_obs(v.buf, c.envs, c.dt, c.mode, int(c.all), ptr(v.idx), obs.ctypes.data + M * 4 * v.dim)
            idx = v.idx[:m]; sw[:] = 0
            if m:
                with torch.no_grad(): z, val_t = net(torch.from_numpy(obs[M:M + m]))
                z = z.numpy().astype(np.float64); a = (rng.random(m) < 1 / (1 + np.exp(-z))).astype(np.uint8)
                act[M:M + m] = a; logp[M:M + m] = -np.logaddexp(0, np.where(a, -z, z)); val[M:M + m] = val_t.numpy()
                lib.rec_open(m, ptr(idx), M, ptr(last), ptr(nxt), ptr(R), ptr(D), ptr(ln), ptr(acc), ptr(disc), ptr(cnt))
                if not c.relative:
                    lib.fs_vec_phase(v.buf, c.envs, ptr(v.ph)); a = a ^ v.ph[idx]
                sw[idx] = a
                if c.all: lib.fs_vec_can(v.buf, c.dt, m, ptr(idx), can.ctypes.data + M)
                M += m
            rew, dn = v.step(sw)
            if nbr is not None: rew = rew @ nbr
            r = sc(rew.reshape(-1), c.rclip); lib.rec_reward(A, ptr(np.ascontiguousarray(r)), c.gamma, ptr(acc), ptr(disc), ptr(cnt))
            if dn.any():
                boot = np.zeros(A)
                if c.all:  # the repo bootstraps from the last observation
                    ix, ob = v.observe(True)
                    with torch.no_grad(): boot[ix] = net(torch.from_numpy(ob))[1].numpy()
                for i in np.flatnonzero(dn):
                    waits.append(v.result(i)[0])
                    for a_ in range(i * v.nj, (i + 1) * v.nj):
                        l = last[a_]
                        if l >= 0: nxt[l] = -1; R[l] = acc[a_] + disc[a_] * boot[a_]; D[l] = 0; ln[l] = cnt[a_]
                        last[a_] = -1; sc.r[a_] = 0; acc[a_] = 0; disc[a_] = 1; cnt[a_] = 0
                    newep(i)
        if c.all:
            ix, ob = v.observe(True)
            with torch.no_grad(): b = net(torch.from_numpy(ob))[1].numpy()
            for a_, x in zip(ix, b):
                l = last[a_]
                if l >= 0: nxt[l] = -1; R[l] = acc[a_] + disc[a_] * x; D[l] = 0; ln[l] = cnt[a_]
        lib.rec_gae(M, ptr(nxt), ptr(R), ptr(D), ptr(ln), ptr(val), c.lam, ptr(adv), ptr(use))
        keep = np.flatnonzero(use[:M]); K = len(keep); keep_t = torch.from_numpy(keep)
        O = torch.from_numpy(obs[:M]); Ac = torch.from_numpy(act[:M].astype(np.float32)); Lp = torch.from_numpy(logp[:M]); Ad = torch.from_numpy(adv[:M]); Rt = Ad + torch.from_numpy(val[:M])
        Cn = torch.from_numpy(can[:M] > 0); st = []; stop = False
        ev = 1 - (Rt[keep_t] - torch.from_numpy(val[:M])[keep_t]).var() / Rt[keep_t].var()
        for e in range(c.epochs):
            order = keep_t[torch.randperm(K)]
            for s in range(0, K - (c.batch // 2 if K > c.batch else 0), c.batch):
                ix = order[s:s + c.batch]; z, vv = net(O[ix]); a, olp, ad = Ac[ix], Lp[ix], Ad[ix]; vl = F.mse_loss(vv, Rt[ix])
                if c.all and c.skip:
                    k = Cn[ix]
                    if k.sum() >= 2: z, a, olp, ad = z[k], a[k], olp[k], ad[k]
                lp = -F.softplus(torch.where(a > 0, -z, z)); en = (F.softplus(z) - z * torch.sigmoid(z)).mean()
                ad = (ad - ad.mean()) / (ad.std() + 1e-8); ra = torch.exp(lp - olp)
                pl = -torch.min(ra * ad, ra.clamp(1 - c.clip, 1 + c.clip) * ad).mean()
                loss = pl - ent * en + c.vf * vl
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), c.gn); opt.step()
                with torch.no_grad(): lr_ = lp - olp; st.append((float((ra - 1 - lr_).mean()), float(((ra - 1).abs() > c.clip).float().mean()), float(en), float(vl)))
            if c.kl and np.mean([x[0] for x in st[-(K // c.batch or 1):]]) > c.kl: break
        done_steps += T * c.envs; it += 1
        if c.ema:
            with torch.no_grad():
                if ema is None: ema = [p.clone() for p in net.parameters()]
                for q, p in zip(ema, net.parameters()): q.lerp_(p, 1 - c.ema)
        if done_steps >= next_eval or done_steps >= c.total:
            next_eval += c.total // c.evals; net.eval()
            dv = [evaluate(net, c.N, d, range(2000, 2000 + c.dev), c.dt, c.mode, c.relative) for d in demands]; s = np.mean(st, 0)
            row = dict(steps=done_steps, hours=done_steps * c.dt / 3600, dev=np.mean([x[:, 0].mean() for x in dv]), dev95=np.mean([x[:, 1].mean() for x in dv]), train=float(np.mean(waits[-60:])) if waits else None, kl=s[0], cf=s[1], ent=s[2], vl=s[3], ev=float(ev), sec=time.time() - t0)
            hist.append({k: None if x is None else float(x) for k, x in row.items()})
            log(f"{c.name} h={row['hours']:.0f} dev=" + " ".join(f"{x[:, 0].mean():.3f}/{x[:, 1].mean():.2f}" for x in dv) + f" train={row['train'] or 0:.2f} kl={s[0]:.4f} cf={s[1]:.3f} ent={s[2]:.3f} ev={float(ev):.2f} {row['sec']:.0f}s", flush=True)
            if row["dev"] < best[0]: best = (row["dev"], {k: p.clone() for k, p in net.state_dict().items()})
    val = lambda: {d: [float(x) for x in evaluate(net, c.N, d, range(100, 110), c.dt, c.mode, c.relative)[:, :2].mean(0)] for d in demands}
    fin = val(); final_state = {k: p.clone() for k, p in net.state_dict().items()}; net.load_state_dict(best[1]); bst = val()
    out = dict(cfg=vars(c), hist=hist, final=fin, best=bst, best_dev=best[0], hours=done_steps * c.dt / 3600, sec=time.time() - t0)
    os.makedirs(c.out, exist_ok=True); json.dump(out, open(f"{c.out}/{c.name}.json", "w"), default=float)
    torch.save(dict(cfg=vars(c), final=final_state, best=best[1]), f"{c.out}/{c.name}.pt")
    f = lambda r: " ".join(f"{d}={x[0]:.3f}/{x[1]:.2f}" for d, x in r.items())
    log(f"DONE {c.name} hours={out['hours']:.0f} final {f(fin)} | best {f(bst)} ({out['sec']:.0f}s)", flush=True); return net, out

def args(argv=None):
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="run"); a("--out", default="runs"); a("--slow", type=int, default=0); a("--down", type=int, default=0); a("--cross", type=int, default=0); a("--flow", type=int, default=0); a("--fut", type=int, default=0); a("--chidden", type=int, nargs="+"); a("--N", type=int, default=2); a("--demand", default="balanced"); a("--dt", type=int, default=1)
    a("--mode", type=int, default=0); a("--speeds", type=int, default=0); a("--net", default="sym"); a("--hidden", type=int, nargs="+", default=[64, 128]); a("--act", default="relu")
    a("--envs", type=int, default=32); a("--steps", type=int, default=3600); a("--total", type=int, default=3686400); a("--batch", type=int, default=4096); a("--epochs", type=int, default=4)
    a("--lr", type=float, default=1e-3); a("--lr_end", type=float, default=1e-4); a("--ent", type=float, default=.01); a("--ent_end", type=float, default=.001); a("--gamma", type=float, default=.995); a("--lam", type=float, default=.975)
    a("--clip", type=float, default=.2); a("--vf", type=float, default=.5); a("--gn", type=float, default=.5); a("--kl", type=float, default=0); a("--ema", type=float, default=0)
    a("--all", type=int, default=0); a("--skip", type=int, default=1); a("--relative", type=int, default=1); a("--pool", type=int, default=0); a("--nbr", type=float, default=.5); a("--stagger", type=int, default=0)
    a("--rclip", type=float, default=10.); a("--seed", type=int, default=0); a("--evals", type=int, default=6); a("--dev", type=int, default=64)
    return p.parse_args(argv)
if __name__ == "__main__": train(args())
