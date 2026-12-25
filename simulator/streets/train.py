# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Train one network for any layout on simulated comparisons. After ../straight/exact2.py, with a new random layout, traffic level and
kind of driver for every simulated hour. At an open decision the simulator is copied: the light leaves its green now, or holds. Every light then follows
the current network for H seconds with the same new arrivals. The network learns "leave" or "hold", weighted by the time saved relative to all time lost in that setting.
With --library, a share of the simulations runs in settings of library.py in which a fixed plan still beats the network. There the lights follow the plan after the decision, instead of the
network: on long streets good plans keep a rhythm that the network cannot find by itself, because it only pays when all lights change together.
The rhythm is learned best in one go (--rhythm FIRST LAST): with a small weight all along, the network stays between the two ways of driving."""
import argparse, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from torch.nn import functional as nnf
from net import *; from settings import *; import library; from dataclasses import replace
class Library:
    """Settings of library.py. led: the plan beats the network, or comes within 2%. One in six settings with a good plan is never trained on and shows whether the rhythm carries over to unseen layouts."""
    def __init__(self, files):
        D = [d for f in files.split(",") for d in json.load(open(f))]; self.sets = [library.setting(d) for d in D]; self.has = [i for i, d in enumerate(D) if d["plan"]]; self.plan = {i: np.array(D[i]["plan"], np.int32) for i in self.has}
        self.hours = {i: library.hours(D[i], self.sets[i]) for i in self.has}; good = [i for i in self.has if D[i]["by_plan"] < D[i]["net"]]; self.unseen = good[::6]; self.by_plan = np.array([D[i].get("by_plan", np.nan) for i in range(len(D))]); self.good = [i for i in good if i not in set(self.unseen)]; self.led = []; self.x = np.full(len(D), np.nan); self.rounds = 0
    def check(self, pool, net):
        """Compares the network with the plans on the same hours: with all of them at first, then every round with those that lead and a third of the others."""
        now = [i for n, i in enumerate(self.has) if not self.rounds or i in self.led or (n + self.rounds) % 3 == 0]; self.rounds += 1
        net.push(); v = Sims(library.HOURS * len(now)); jobs = [(n, i, k) for n, (i, k) in enumerate((i, k) for i in now for k in range(library.HOURS))]
        for n, i, k in jobs: v.reset(n, self.sets[i].lay, *self.hours[i][k], self.sets[i].drivers)
        list(pool.map(lambda j: lib.roll_drive(v.at(j[0]), HOUR), jobs)); r = np.array([library.goal(v.score(n)) for n, _, _ in jobs]).reshape(-1, library.HOURS).mean(1); x = self.x; x[now] = r / self.by_plan[now]; self.led = [i for i in self.has if x[i] > .98 and i not in set(self.unseen)]
        m = lambda q: 100 * (np.exp(np.nanmean(np.log(x[q]))) - 1); return f"against good plans {m(self.good):+.1f}% (unseen {m(self.unseen):+.1f}%), {len(self.led)} led"
    def pick(self, rng): i = self.led[rng.integers(len(self.led))]; return replace(self.sets[i], plan=self.plan[i], lead=int(rng.integers(2)))
class Stream:
    """`envs` simulations, each in its own random setting, redrawn after every hour."""
    def __init__(self, envs, rng, dim, a, cap=3000, books=None):
        self.books = books; self.n, self.rng, self.a, self.cap = envs, rng, a, cap; self.v = Sims(envs); self.set = [None] * envs; self.obs = np.zeros((envs, cap, 4 * dim + 4), np.float32); self.out = np.zeros((4, envs, cap), np.float32); self.lost = np.zeros(envs)
        self.seed = [C.c_uint64(int(rng.integers(1 << 62))) for _ in range(envs)]; self.fresh = True
    def new(self, i):
        s = self.set[i] = self.books.pick(self.rng) if self.books and self.books.led and self.rng.random() < self.a.led else random_setting(self.rng, self.a.today); self.v.reset(i, s.lay, *s.traffic(self.rng), s.drivers); s.p = min(.3, self.a.p * (90 * 60 / (s.H * s.cars)) ** .5) * (1. if s.plan is None else self.a.led_p)   # large layouts are sampled less, and their examples count more
    def run(self, i, secs, p):
        s = self.set[i]; one = C.c_double(); n = lib.roll_fresh(self.v.at(i), secs, p, self.a.eps, s.H, 1, ptr(s.rates), END, C.addressof(self.seed[i]), self.cap, ptr(self.obs[i]), ptr(self.out[0, i]), None, *(self.a.focus if s.plan is None else (-99., 99., 1.)), ptr(self.out[1, i]), ptr(self.out[2, i]), C.addressof(one), ptr(s.plan) if s.plan is not None else None, s.lead); self.lost[i] = one.value / secs; return n
    def collect(self, pool, want):
        """At least `want` examples in which the network drives itself, and those in which a plan leads: inputs, time saved by leaving, weight. All examples led by a plan together weigh --led_weight times as much as the others."""
        if self.fresh:   # spread the simulations over the hour
            for i in range(self.n): self.new(i)
            list(pool.map(lambda i: lib.roll_drive(self.v.at(i), i * 3600 // self.n), range(self.n))); self.fresh = False
        O, G, W, led, got, hours = [], [], [], [], 0, 0.
        while got < want:
            n = list(pool.map(lambda i: self.run(i, 600, self.set[i].p), range(self.n))); assert max(n) < self.cap
            for i, k in enumerate(n):
                s = self.set[i]; g = self.out[0, i, :k].copy(); O.append(self.obs[i, :k].astype(np.float16)); G.append(g); W.append(np.minimum(np.abs(g), self.a.clip) / (max(self.lost[i], .3) * s.p)); led.append(np.full(k, s.plan is not None)); got += k * (s.plan is None); hours += 2 * k * s.H / 3600
                if self.v.time(i) >= HOUR: self.new(i)
        w, led = np.concatenate(W).astype(np.float32), np.concatenate(led); own = w[~led].sum(); raw = w[led].sum() / own
        if led.any(): w[led] *= self.a.led_weight * own / w[led].sum()
        return np.concatenate(O), np.concatenate(G), w / w[~led].mean(), hours, f"led {led.mean():.0%} of examples, {raw:.2f} x the weight before scaling" if led.any() else ""
class Judge:
    """Fixed settings that training never sees, scored against a reference network."""
    def __init__(self, sets, hours, seed): self.sets, self.hours = sets, hours; rng = np.random.default_rng(seed); self.traffic = [[s.traffic(rng) for _ in range(hours)] for s in sets]; self.ref = None
    def run(self, pool, net):
        net.push(); v = Sims(len(self.sets) * self.hours); jobs = [(i, k) for i in range(len(self.sets)) for k in range(self.hours)]
        for n, (i, k) in enumerate(jobs): v.reset(n, self.sets[i].lay, *self.traffic[i][k], self.sets[i].drivers)
        list(pool.map(lambda n: lib.roll_drive(v.at(n), HOUR), range(len(jobs)))); return np.array([v.score(n) for n in range(len(jobs))]).reshape(len(self.sets), self.hours, 7).mean(1)
    def show(self, r):
        """Mean change against the reference in percent, over all settings and by group. Delay counts every car and the time it waits outside."""
        x = 100 * (np.exp(np.log(r[:, 0] / self.ref[:, 0])) - 1); S = self.sets; g = lambda f: float(np.mean([y for y, s in zip(x, S) if f(s)] or [np.nan]))
        return f"all {x.mean():+.1f}% [perfect {g(lambda s: s.drivers == PERFECT):+.1f} imperfect {g(lambda s: s.drivers != PERFECT):+.1f} | short {g(lambda s: s.block < 170):+.1f} mid {g(lambda s: 170 <= s.block < 250):+.1f} long {g(lambda s: s.block >= 250):+.1f} | light {g(lambda s: s.scale < .8):+.1f} heavy {g(lambda s: s.scale > 1.2):+.1f}] p95 {100 * (np.exp(np.mean(np.log(r[:, 1] / self.ref[:, 1]))) - 1):+.1f}% left {r[:, 4].sum():.0f}"
def dev_sets(n=64, seed=4242): rng = np.random.default_rng(seed); return [random_setting(rng, 0.) for _ in range(n)]
def today_sets(): return [Setting(grid(n, n, 200), d, 1., dr, "today") for dr in (PERFECT, IMPERFECT) for n in (2, 3) for d in DEMANDS]
def main():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--name", default="any"); a("--init", required=True); a("--blocks", default="split,far,dist,bins,out,outfar,sig2,flow,count"); a("--wide", type=int, nargs=2); a("--seed", type=int, default=0); a("--iters", type=int, default=12); a("--resume", type=int, default=0); a("--n", type=float, default=100e3); a("--p", type=float, default=.06); a("--eps", type=float, default=.02); a("--focus", type=float, nargs=3, default=[-2.5, 3.5, .1])
    a("--library", default=""); a("--led", type=float, default=.25); a("--led_weight", type=float, default=.3); a("--led_p", type=float, default=.5); a("--rhythm", type=int, nargs=2, default=(0, 0), help="rounds in which examples led by plans count most"); a("--today", type=float, default=.15); a("--clip", type=float, default=1e9); a("--fair", type=float, default=0.05); a("--warm", type=float, default=0.); a("--envs", type=int, default=96); a("--keep", type=int, default=10); a("--passes", type=float, default=2.); a("--batch", type=int, default=2048); a("--lr", type=float, default=6e-4); a("--lr_end", type=float, default=4e-5); a("--wd", type=float, default=0.); a("--ema", type=float, default=.998); a("--threads", type=int, default=4); a("--hours", type=int, default=1); a("--ref", required=True); a("--judge_every", type=int, default=1); a("--copy")
    c = p.parse_args(); file = f"runs/{c.name}.pt"; old = torch.load(file, weights_only=False) if c.resume and os.path.exists(file) else None; hist = old["hist"] if old else []; c.first = hist[-1]["it"] + 1 if old else 1; c.init = file if old else c.init   # --resume 1 goes on after the last finished round
    torch.set_num_threads(c.threads); lib.fs_fair(c.fair); torch.manual_seed(c.seed); rng = np.random.default_rng([99_000 + c.seed, c.first]); pool = ThreadPoolExecutor(c.threads); say = lambda *x: print(*x, flush=True); t0 = time.time()
    net = load(c.init, mask_of(c.blocks.split(",")))
    if c.wide and (net.e, net.h) != tuple(c.wide): net = widen(net, *c.wide)
    dev, today = Judge(dev_sets(), c.hours, 1), Judge(today_sets(), 6, 2); ref = load(c.ref)
    for j in (dev, today): j.ref = j.run(pool, ref)
    say(c.name, vars(c)); say(f"reference network: dev delay {dev.ref[:, 0].mean():.2f} s, left {dev.ref[:, 4].sum():.0f}, today {today.ref[:, 0].round(2).tolist()}  {time.time() - t0:.0f}s")
    def judge(it, extra=""):
        r, q = dev.run(pool, net), today.run(pool, net); x = 100 * (q[:, 0] / today.ref[:, 0] - 1); say(f"{c.name} it={it} {dev.show(r)} | today perfect {x[:6].mean():+.1f}% imperfect {x[6:].mean():+.1f}% {extra} {time.time() - t0:.0f}s"); hist.append(dict(it=it, dev=r.tolist(), today=q.tolist(), sec=time.time() - t0))
    if not old: judge(0)
    books = Library(c.library) if c.library else None; col = Stream(c.envs, rng, net.dim, c, books=books); par = list(net.parameters()); avg = [q.detach().clone() for q in par]; opt = torch.optim.AdamW(par, lr=c.lr, weight_decay=c.wd); buf = []; hours = 0.; steps = 0
    usual = c.led, c.led_p, c.led_weight
    for it in range(c.first, c.iters + 1):
        if books: c.led, c.led_p, c.led_weight = (.35, 1., 1.5) if c.rhythm[0] <= it <= c.rhythm[1] else usual
        t = time.time(); note = books.check(pool, net) if books else ""; net.push(half=True); o, g, w, h, mix = col.collect(pool, c.n); hours += h; tc = time.time() - t; t = time.time(); lr = c.lr * (c.lr_end / c.lr) ** ((it - 1) / max(1, c.iters - 1)); buf.append((torch.from_numpy(o), torch.from_numpy((g > 0).astype(np.float32)), torch.from_numpy(w))); buf = buf[-c.keep:]; off = np.concatenate([[0], np.cumsum([len(b[1]) for b in buf])]); L = []
        for q in opt.param_groups: q["lr"] = lr
        left = c.passes
        while left > 0:
            order = torch.randperm(int(off[-1]))[:int(min(1., left) * off[-1])].numpy(); left -= 1
            for s in range(0, len(order) - c.batch + 1, c.batch):
                ix = np.sort(order[s:s + c.batch]); cut = np.searchsorted(ix, off); part = [torch.from_numpy(ix[cut[i]:cut[i + 1]] - off[i]) for i in range(len(buf))]; x, y, ww = (torch.cat([b[f][q] for b, q in zip(buf, part)]) for f in range(3))
                loss = (nnf.binary_cross_entropy_with_logits(net(x.float()), y, reduction="none") * ww).mean(); opt.zero_grad(); loss.backward(); opt.step(); L.append(float(loss.detach())); steps += 1; share = max(1 - c.ema, c.warm / (c.warm + steps))   # --warm 5: the average of the weights starts short and grows, --warm 0: it starts from the given network
                with torch.no_grad():
                    for q, r in zip(avg, par): q.lerp_(r, share)
        live = [q.detach().clone() for q in par]   # drive, score and save with the running average of the weights
        with torch.no_grad():
            for q, r in zip(par, avg): q.copy_(r)
        info = f"loss={np.mean(L):.4f} n={off[-1]} branch hours={hours:.0f} collect={tc:.0f}s fit={time.time() - t:.0f}s {note} {mix}"
        if it % c.judge_every == 0 or it == c.iters: judge(it, info)
        save(net, file + ".tmp", args=vars(c), hist=hist); os.replace(file + ".tmp", file)
        if c.copy:   # a pause of the machine then costs one round at most
            for d, f in (("runs", file), ("logs", f"logs/{c.name}.log")):
                if os.path.exists(f): os.makedirs(f"{c.copy}/{d}", exist_ok=True); shutil.copyfile(f, f"{c.copy}/{d}/{os.path.basename(f)}")
        if it < c.iters:
            with torch.no_grad():
                for q, r in zip(par, live): q.copy_(r)
    say("DONE", c.name)
if __name__ == "__main__": main()
