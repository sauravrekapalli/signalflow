# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""Score checkpoints: ev.py demand N seeds(a-b) which ckpt..."""
import sys, argparse, numpy as np, torch
from ppo2 import make_net, evaluate, args, lib
def load(p, which="final"):
    d = torch.load(p, weights_only=False); base = vars(args([])); base.update(d["cfg"]); c = argparse.Namespace(**base); net = make_net(c)
    if 'n.policy_head.bias' in d[which] and net.n.policy_head.bias is None: net.n.policy_head.register_parameter('bias', torch.nn.Parameter(torch.zeros(2)))   # trained before the head lost its bias
    net.load_state_dict(d[which]); return c, net
if __name__ == "__main__":
    dem, N, sd, which = sys.argv[1:5]; a, b = map(int, sd.split("-"))
    for p in sys.argv[5:]:
        c, net = load(p, which); r = evaluate(net, int(N), dem, range(a, b), c.dt, c.mode, c.relative)
        print(f"{p.split('/')[-1]:24s} {which} {dem} {N}x{N} seeds {sd}: {r[:,0].mean():.3f} / {r[:,1].mean():.2f}  left={int((r[:,3]-r[:,2]).sum())}", flush=True)
