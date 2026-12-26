# SPDX-License-Identifier: EPL-2.0
# Copyright (c) 2026 Saurav Rekapalli
"""The network for one light, in torch, and its hand-over to the C code. Same shape as the repo's ApproachBody: one encoder reads each approach,
the two directions of a street are added, the green street goes before the red one, and the answer is how much the light wants to leave its green."""
import numpy as np, torch
from torch import nn
from lib import *
BLOCKS = ("base", "split", "far", "dist", "bins", "out", "outfar", "sig2", "flow", "count", "long", "habit", "cross", "ahead"); SIZE = (110, 58, 29, 2, 26, 29, 29, 10, 2, 4, 10, 10, 30, 15)
def mask_of(names): return sum(1 << BLOCKS.index(n) for n in names if n) | 1
def blocks_of(mask):
    """Block name -> slice of an approach's numbers."""
    p, r = 0, {}
    for i, (n, k) in enumerate(zip(BLOCKS, SIZE)):
        if mask >> i & 1: r[n] = slice(p, p + k); p += k
    return r
def columns(mask):
    """Where the numbers of these blocks sit in a row of inputs that holds all blocks."""
    full, dim = blocks_of(mask_of(BLOCKS)), sum(SIZE); one = np.concatenate([np.arange(full[n].start, full[n].stop) for n in blocks_of(mask)]); return np.concatenate([one + d * dim for d in range(4)] + [np.arange(4 * dim, 4 * dim + 4)])
class Net(nn.Module):
    def __init__(self, mask, e=64, h=128):
        super().__init__(); self.mask, self.e, self.h = mask | 1, e, h; self.dim = sum(k for i, k in enumerate(SIZE) if self.mask >> i & 1)
        lin = lambda i, o, g=2 ** .5: self._orth(nn.Linear(i, o), g); self.a, self.b = lin(self.dim, e), lin(e, e); self.c = lin(2 * e + 3, h); self.o = nn.Linear(h, 1, bias=False); nn.init.orthogonal_(self.o.weight, .01)
    @staticmethod
    def _orth(l, g): nn.init.orthogonal_(l.weight, g); nn.init.zeros_(l.bias); return l
    def forward(self, x):
        u = torch.tanh(self.b(torch.tanh(self.a(x[:, :-4].reshape(-1, 4, self.dim))))); ns, ew = u[:, 0] + u[:, 2], u[:, 1] + u[:, 3]; g = x[:, -4:]; t = g[:, :1]
        return self.o(torch.tanh(self.c(torch.cat([ns + t * (ew - ns), ew + t * (ns - ew), g[:, 1:]], 1)))).squeeze(1)
    def push(self, half=False):
        """Make this the network that drives the lights in C. half: weights in half precision, for training runs."""
        assert lib.roll_view(self.mask) == self.dim; f = lambda x: np.ascontiguousarray(x.detach().numpy(), np.float32)
        w = [f(self.a.weight.T), f(self.a.bias), f(self.b.weight.T), f(self.b.bias), f(self.c.weight.T), f(self.c.bias), f(self.o.weight[0])]; lib.net5_set(0, self.e, self.h, *[ptr(x) for x in w]); lib.net5_half(int(half))
def load(path, mask=None, hidden=None, which="final"):
    """A checkpoint of this folder, or one of ../straight (81 or 110 inputs). Inputs it does not have start with weight zero, so its answers stay the same."""
    d = torch.load(path, weights_only=False); s = d[which] if which in d else d["final"]
    if "any" not in d:
        p = s["n.policy_head.weight"]; s = {"a.weight": s["n.actor.encoder.0.weight"], "a.bias": s["n.actor.encoder.0.bias"], "b.weight": s["n.actor.encoder.2.weight"], "b.bias": s["n.actor.encoder.2.bias"], "c.weight": s["n.actor.head.0.weight"], "c.bias": s["n.actor.head.0.bias"], "o.weight": (p[1] - p[0])[None]}; old = 1
    else: old = d["any"]["mask"]
    net = Net(old if mask is None else mask, s["a.weight"].shape[0], s["c.weight"].shape[0]); W = torch.zeros(net.e, net.dim); A = s["a.weight"]; new = blocks_of(net.mask); src = blocks_of(old)
    for n, k in src.items():
        assert n in new, f"the network reads block {n}, which mask {net.mask} leaves out"; x = A[:, k] if n != "base" else A[:, :110]; W[:, new[n].start:new[n].start + x.shape[1]] = x
    net.load_state_dict({**s, "a.weight": W}); return net
def widen(net, e, h):
    """The same answers from a larger network: the new units read random mixtures and nobody listens to them yet."""
    big = Net(net.mask, e, h); old, new = net.state_dict(), big.state_dict(); n, m = net.e, net.h; g = lambda w: w * float(old["a.weight"].std() / w.std()) if w.numel() else w
    A = new["a.weight"]; A[n:] = g(A[n:]); A[:n] = old["a.weight"]; new["a.bias"][:n] = old["a.bias"]; B = new["b.weight"]; B[:n] = 0; B[:n, :n] = old["b.weight"]; new["b.bias"][:n] = old["b.bias"]
    W = new["c.weight"]; keep = torch.cat([torch.arange(n), e + torch.arange(n), 2 * e + torch.arange(3)]); W[:m] = 0; W[:m, keep] = old["c.weight"]; new["c.bias"][:m] = old["c.bias"]; O = new["o.weight"]; O[:] = 0; O[:, :m] = old["o.weight"]
    big.load_state_dict(new); return big
def save(net, path, **more): torch.save(dict(any=dict(mask=net.mask, blocks=list(blocks_of(net.mask)), hidden=(net.e, net.h)), final={k: v.clone() for k, v in net.state_dict().items()}, **more), path)
