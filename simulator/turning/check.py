# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""C against torch, light rules, bookkeeping, and layouts with other lengths."""
from env import *
torch.manual_seed(1); rng = np.random.default_rng(3); net = Net((64, 64, 128)) if len(sys.argv) < 2 else Net((128, 64, 128))
for p in net.parameters(): p.data += .3 * torch.randn_like(p) * p.abs().mean()
net.push(); o = np.zeros(OBS, np.float32); z = np.zeros(6, np.float32); li = np.zeros(12, np.int32); want = np.zeros(16, np.uint8); cost = np.zeros(16); w = World()
for q in [today(2, "rush_ew"), *[random_setting(rng, project=0.) for _ in range(6)]]:
    w.random(q, seed=5); mx = tot = 0; big = np.zeros(FA)
    for t in range(3600):
        for j in range(w.nj):
            L.tl_light(w.p, j, ptr(li)); m = li[11]; ok = [k for k in range(6) if m >> k & 1]; want[j] = li[0]
            if len(ok) > 1 and t % 97 == 0: L.tl_observe(w.p, j, ptr(o)); L.an_logits(ptr(o), int(li[0]), ptr(z)); y = net.logits(torch.from_numpy(o)[None], torch.tensor([int(li[0])])).detach().numpy()[0]; mx = max(mx, np.abs(y - z).max()); big = np.maximum(big, np.abs(o.reshape(4, FA)).max(0))
            if len(ok) > 1 and rng.random() < .08: want[j] = rng.choice(ok)
        L.tl_step(w.p, ptr(want), ptr(cost)); tot += cost[:w.nj].sum()
    r, left = w.result(); print(f"{q.lay.nx}x{q.lay.ny} {q.name:28s} C/torch {mx:.1e}  costs {tot:.1f} cars {r.sum():.1f}  n {len(r)} left {left}  largest input {big.max():.2f}, inputs never used {int((big == 0).sum())}"); assert mx < 1e-3 and abs(tot - r.sum()) < 1e-5 * tot
