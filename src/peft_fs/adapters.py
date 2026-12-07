"""Low-rank adapters on a frozen nn.Linear, y = W x + b, with W of shape (out, in).

| method | update ΔW | trainable per layer | init |
|---|---|---|---|
| LoRA (Hu et al. 2021) | (α/r) · B A | r(in + out) | A Kaiming, B = 0 |
| rsLoRA (Kalajdzievski 2023) | (α/√r) · B A | same | same |
| LoRA+ (Hayou et al. 2024) | as LoRA, B trained at λ× the learning rate | same | same |
| PiSSA (Meng et al. 2024) | B A on W's top-r singular subspace, W → residual | same | SVD of W |
| DoRA (Liu et al. 2024) | W' = m · (W + sBA) / ‖W + sBA‖_row | r(in + out) + out | m = ‖W‖_row |
| VeRA (Kopiczko et al. 2024) | diag(b) B diag(d) A; A, B frozen, shared | r + out | d=0.1, b=0 |

**Why rsLoRA.** With α/r scaling, the update B A x of a rank-r adapter has the same size
for every r only while training stays lazy. Once learning is non-trivial, α/r makes
the update shrink as r grows: the gradients reach B and A at a fixed size, but the
output is divided by r. A rank-256 adapter then learns like a much smaller one. The
α/√r scaling keeps the learning rate stable across ranks, which is the
"rank-stabilised" in the name.

**Why LoRA+.** With B = 0 at init, A gets no gradient at first, and B's gradient is the
one that matters. In the infinite-width limit the efficient learning rates of A and B
differ by a factor that grows with width.

Every adapter has ``merge()``, which returns an nn.Linear with the update folded in. A
merged model serves at exactly the base model's cost, and the tests check it equals
the adapter's forward pass.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32.0, method="lora", shared=None):
        super().__init__()
        self.method, self.r = method, r
        out_f, in_f = base.weight.shape
        W = base.weight.data
        self.register_buffer("W", W.clone())
        self.register_buffer("bias", None if base.bias is None else base.bias.data.clone())
        self.scale = alpha / math.sqrt(r) if method == "rslora" else alpha / r
        dev = W.device
        if method == "vera":
            self.register_buffer("A", shared[0])
            self.register_buffer("B", shared[1])
            self.d = nn.Parameter(torch.full((r,), 0.1, device=dev))
            self.b = nn.Parameter(torch.zeros(out_f, device=dev))
            self.scale = 1.0
            return
        self.A = nn.Parameter(torch.empty(r, in_f, device=dev))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        if method == "pissa":
            U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
            root = (S[:r] / self.scale).sqrt()
            self.A.data = root[:, None] * Vh[:r]
            self.B.data = U[:, :r] * root[None, :]
            self.W = (W.float() - self.scale * self.B.data @ self.A.data).to(W.dtype)
        if method == "dora":
            self.m = nn.Parameter(W.float().norm(dim=1))

    def delta(self):
        if self.method == "vera":
            return (self.b[:, None] * self.B) @ (self.d[:, None] * self.A)
        return self.scale * self.B @ self.A

    def forward(self, x):
        W = self.W.to(x.dtype)
        if self.method == "vera":
            z = (x @ self.A.t().to(x.dtype)) * self.d.to(x.dtype)
            y = x @ W.t() + (z @ self.B.t().to(x.dtype)) * self.b.to(x.dtype)
        else:
            y = x @ W.t() + self.scale * (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype)
        if self.method == "dora":
            # the norm is treated as a constant in the backward pass (DoRA §4.3)
            norm = (self.W.float() + self.delta().float()).norm(dim=1).detach()
            y = y * (self.m / norm).to(x.dtype)
        return y if self.bias is None else y + self.bias.to(x.dtype)

    @torch.no_grad()
    def merged_weight(self):
        Wm = self.W.float() + self.delta().float()
        if self.method == "dora":
            Wm = Wm * (self.m.float() / Wm.norm(dim=1))[:, None]
        return Wm

    @torch.no_grad()
    def merge(self):
        out_f, in_f = self.W.shape
        lin = nn.Linear(in_f, out_f, bias=self.bias is not None, device=self.W.device,
                        dtype=self.W.dtype)  # fmt: skip
        lin.weight.copy_(self.merged_weight().to(self.W.dtype))
        if self.bias is not None:
            lin.bias.copy_(self.bias)
        return lin


def _shared_vera(shape, r, device, seed=0):
    out_f, in_f = shape
    g = torch.Generator().manual_seed(seed + 7919 * out_f + in_f)
    A = torch.empty(r, in_f)
    B = torch.empty(out_f, r)
    nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
    nn.init.kaiming_uniform_(B, a=math.sqrt(5), generator=g)
    return A.to(device), B.to(device)


def inject(model, targets, method="lora", r=16, alpha=32.0):
    """Freeze the model and wrap every nn.Linear whose name ends in one of ``targets``."""
    for p in model.parameters():
        p.requires_grad_(False)
    shared = {}
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and any(full.endswith(t) for t in targets):
                sh = None
                if method == "vera":
                    key = tuple(child.weight.shape)
                    if key not in shared:
                        shared[key] = _shared_vera(key, r, child.weight.device)
                    sh = shared[key]
                setattr(mod, cname, Adapter(child, r, alpha, method, sh))
    return model


def merge_all(model):
    for _name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, Adapter):
                setattr(mod, cname, child.merge())
    return model


def param_groups(model, lr, loraplus_ratio=None, weight_decay=0.0):
    """Trainable parameters; with LoRA+ the B matrices get lr × ratio."""
    a, b = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (b if loraplus_ratio and n.endswith(".B") else a).append(p)
    groups = [{"params": a, "lr": lr, "weight_decay": weight_decay}]
    if b:
        groups.append({"params": b, "lr": lr * loraplus_ratio, "weight_decay": weight_decay})
    return groups


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
