# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""PPO on random street layouts, demands, turn shares and drivers. Traffic runs in C on all cores, the updates in torch."""
import argparse; from env import *
from torch.nn import functional as F
def args(argv=None):
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="run"); a("--init"); a("--project", type=float, default=.35); a("--straight", type=float, default=.2); a("--phases", type=int, default=6); a("--signals", type=int, default=1, help="0 hides which cars will turn")
    a("--hidden", type=int, nargs=3, default=[64, 64, 128]); a("--hold", type=float, default=2.); a("--envs", type=int, default=12); a("--iters", type=int, default=128); a("--batch", type=int, default=2048); a("--epochs", type=int, default=4); a("--records", type=int, default=64000)
    a("--lr", type=float, default=1e-3); a("--lr_end", type=float, default=1e-4); a("--ent", type=float, default=.01); a("--ent_end", type=float, default=.001); a("--gamma", type=float, default=.995); a("--lam", type=float, default=.975); a("--nbr", type=float, default=.5)
    a("--clip", type=float, default=.2); a("--vf", type=float, default=.5); a("--gn", type=float, default=.5); a("--perhour", type=int, default=1); a("--seed", type=int, default=0); a("--threads", type=int, default=4); a("--evals", type=int, default=8); a("--warm", type=int, default=0); a("--resume", type=int, default=0)
    return p.parse_args(argv)
def masked(z, m): return z.masked_fill(~m, -1e9)
def train(c):
    L.tl_inputs(c.signals); torch.set_num_threads(c.threads); torch.manual_seed(c.seed); rng = np.random.default_rng(55_000 + c.seed); pool = ThreadPoolExecutor(c.threads)
    if c.init: ck = torch.load(c.init, weights_only=False); c.hidden, c.hold = list(ck["cfg"]["hidden"]), ck["cfg"]["hold"]
    net = Net(tuple(c.hidden), c.hold)
    if c.init: net.load_state_dict(ck["net"])
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, eps=1e-5); W = [World() for _ in range(c.envs)]; B = [None] * c.envs; tot = np.zeros(c.envs, np.float32); var = None; t0 = time.time(); hist = []; bits = torch.arange(6); S = {k: v for k, v in (("turns", suite(hours=8, base_=60_000)), ("straight", suite((0., 0.), 6, 60_000)), ("random", random_suite(48, 777)))}
    def store(n):   # record arrays for n lights, kept between rounds
        m = int(3600 * n * .95); z = lambda t, *w: np.zeros((m, *w), t); return dict(ob=z(np.uint16, OBS), ph=z(np.uint8), mk=z(np.uint8), ac=z(np.uint8), lp=z(np.float32), R=z(np.float32), G=z(np.float32), ln=z(np.int32), nx=z(np.int32), adv=z(np.float32), ret=z(np.float32), m=m)
    def one(i):
        q = Q[i]; k = q.lay.nx * q.lay.ny
        if B[i] is None or B[i]["m"] < int(3600 * k * .95): B[i] = store(k)
        W[i].random(q, int(seeds[i]), c.phases); b = B[i]; n = L.tl_roll(W[i].p, c.nbr, c.gamma, C.byref(C.c_uint64(int(seeds[i]) ^ 0x5bd1e995)), b["m"], *[ptr(b[k]) for k in ("ob", "ph", "mk", "ac", "lp", "R", "G", "ln", "nx")], tot.ctypes.data + 4 * i); assert n > 0; return n
    def dev(line):
        net.push(); r = {k: score(pool, v, phases=c.phases) for k, v in S.items()}; hist.append(dict(line=line, **{k: {a: b.tolist() for a, b in x.items()} for k, x in r.items()})); return " | dev " + " ".join(f"{k}={gmean(x):.3f}/{gmean(x, 1):.2f}({int(sum(y[2] for y in x.values()))})" for k, x in r.items())
    if c.init: print(f"{c.name} it=0" + dev("0"), flush=True)
    state, it0 = f"runs/{c.name}.state", 0
    if c.resume and os.path.exists(state): s = torch.load(state, weights_only=False); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); var, hist, it0 = s["var"], s["hist"], s["it"]; rng = np.random.default_rng(55_000 + c.seed + 1000 * it0); torch.manual_seed(c.seed + 1000 * it0); print(f"{c.name} goes on after iteration {it0}", flush=True)
    for it in range(it0, c.iters):
        fr = it / c.iters; lr = c.lr + (c.lr_end - c.lr) * fr; ent = c.ent + (c.ent_end - c.ent) * fr
        if it < c.warm: lr *= (it + 1) / (c.warm + 1)
        for g in opt.param_groups: g["lr"] = lr
        net.push(); Q = [random_setting(rng, c.project, c.straight) for _ in range(c.envs)]; seeds = rng.integers(1 << 62, size=c.envs); t = time.time(); n = list(pool.map(one, range(c.envs))); tr = time.time() - t; t = time.time(); off = np.concatenate([[0], np.cumsum(n)]); cat = lambda k: torch.from_numpy(np.concatenate([B[i][k][:m] for i, m in enumerate(n)]))
        O = torch.from_numpy(cat("ob").numpy().view(np.float16)); PH = cat("ph").long(); M = (cat("mk").long()[:, None] >> bits & 1).bool(); A = cat("ac").long(); LP = cat("lp"); N = len(PH); V = torch.zeros(N)
        with torch.no_grad():
            for s in range(0, N, 16384): V[s:s + 16384] = net.value(O[s:s + 16384].float(), PH[s:s + 16384])
        v = V.numpy()
        def gae(sc):
            for i, k in enumerate(n): b = B[i]; L.tl_gae(k, ptr(b["R"]), ptr(b["G"]), ptr(b["ln"]), ptr(b["nx"]), ptr(v[off[i]:off[i + 1]]), c.lam, sc, ptr(b["adv"]), ptr(b["ret"]))
        if var is None: gae(1.); var = float(cat("ret").var())
        gae(math.sqrt(var)); var = (var * (it + 1) + float(cat("ret").var())) / (it + 2); AD = cat("adv"); RT = AD + V; st = []; ev = 1 - float((RT - V).var() / RT.var())
        if c.perhour:   # every hour counts the same, however busy it is
            for i in range(c.envs): AD[off[i]:off[i + 1]] /= AD[off[i]:off[i + 1]].std() + 1e-8
        for e in range(c.epochs):
            o = torch.randperm(N)[:c.records]
            for s in range(0, len(o) - c.batch // 2, c.batch):
                ix = o[s:s + c.batch]; x = O[ix].float(); q = torch.log_softmax(masked(net.logits(x, PH[ix]), M[ix]), -1); l = q.gather(1, A[ix, None])[:, 0]; en = -(q.exp() * q.masked_fill(~M[ix], 0.)).sum(-1).mean()
                ad = AD[ix]; ad = (ad - ad.mean()) / (ad.std() + 1e-8); ra = torch.exp(l - LP[ix]); pl = -torch.min(ra * ad, ra.clamp(1 - c.clip, 1 + c.clip) * ad).mean(); vl = F.mse_loss(net.value(x, PH[ix]), RT[ix])
                opt.zero_grad(); (pl - ent * en + c.vf * vl).backward(); nn.utils.clip_grad_norm_(net.parameters(), c.gn); opt.step(); st.append((float((ra - 1 - (l - LP[ix])).mean().detach()), float(en.detach()), float(vl.detach())))
        s = np.mean(st, 0); line = f"{c.name} it={it + 1} h={(it + 1) * c.envs} train={np.exp(np.log(tot).mean()):.1f} kl={s[0]:.4f} ent={s[1]:.3f} ev={ev:.2f} n={N} drive={tr:.0f}s fit={time.time() - t:.0f}s"
        if (it + 1) % max(1, c.iters // c.evals) == 0 or it + 1 == c.iters: line += dev(str(it + 1)); torch.save(dict(cfg=vars(c), net=net.state_dict(), hist=hist), f"runs/{c.name}.pt")
        print(line + f" {time.time() - t0:.0f}s", flush=True)
        if c.resume and (it + 1) % 5 == 0: torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), var=var, hist=hist, it=it + 1), state + ".new"); os.replace(state + ".new", state)
    print("DONE", c.name, flush=True); return net
if __name__ == "__main__": train(args())
