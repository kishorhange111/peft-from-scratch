import math

import pytest
import torch
from torch import nn

from peft_fs import Adapter, count_trainable, inject, merge_all, param_groups

METHODS = ["lora", "rslora", "pissa", "dora", "vera"]


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(),
                         nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 8))  # fmt: skip


def _train(model, steps=200, lr=1e-2, ratio=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(256, 32, generator=g)
    Y = torch.sin(X[:, :8] * 2) + X[:, 8:16] ** 2
    opt = torch.optim.Adam(param_groups(model, lr, ratio))
    for _ in range(steps):
        loss = ((model(X) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())


@pytest.mark.parametrize("method", METHODS)
def test_adapter_starts_as_the_base_model(method):
    net = _net()
    x = torch.randn(10, 32)
    ref = net(x)
    inject(net, ["0", "2", "4", "6"], method, r=4)
    assert torch.allclose(net(x), ref, atol=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_merge_reproduces_the_trained_adapter_exactly(method):
    net = inject(_net(), ["0", "2", "4", "6"], method, r=4)
    _train(net, steps=30)
    x = torch.randn(10, 32)
    y = net(x)
    merged = merge_all(net)
    assert not any(isinstance(m, Adapter) for m in merged.modules())
    assert torch.allclose(merged(x), y, atol=1e-5)


def test_only_adapter_parameters_train_and_counts_match_the_formulas():
    r = 4
    counts = {}
    for method in METHODS:
        net = inject(_net(), ["0", "2", "4", "6"], method, r=r)
        counts[method] = count_trainable(net)
    shapes = [(64, 32), (32, 64), (64, 32), (8, 64)]
    lora = sum(r * (i + o) for o, i in shapes)
    assert counts["lora"] == counts["rslora"] == counts["pissa"] == lora
    assert counts["dora"] == lora + sum(o for o, _ in shapes)
    assert counts["vera"] == sum(r + o for o, _ in shapes)


def test_pissa_puts_the_top_singular_directions_in_the_adapter():
    torch.manual_seed(0)
    lin = nn.Linear(48, 40)
    ad = Adapter(lin, r=6, alpha=12.0, method="pissa")
    W = lin.weight.data
    assert torch.allclose(ad.W + ad.delta(), W, atol=1e-5)  # residual + adapter = W
    S = torch.linalg.svdvals(W)
    assert torch.allclose(torch.linalg.svdvals(ad.delta())[:6], S[:6], atol=1e-4)
    # the residual keeps exactly the remaining spectrum
    assert torch.allclose(torch.linalg.svdvals(ad.W)[: 40 - 6], S[6:], atol=1e-4)


def test_rslora_scale_and_rank_behaviour():
    lin = nn.Linear(16, 16)
    assert Adapter(lin, r=4, alpha=8.0, method="lora").scale == 2.0
    assert Adapter(lin, r=4, alpha=8.0, method="rslora").scale == 4.0
    assert math.isclose(Adapter(lin, r=64, alpha=8.0, method="rslora").scale, 1.0)


def test_rslora_keeps_high_rank_adapters_learning():
    """At r = 64 the α/r scale shrinks the update 8× relative to α/√r, and loss lags."""
    losses = {m: _train(inject(_net(), ["0", "2", "4", "6"], m, r=64, alpha=16), lr=2e-3)
              for m in ("lora", "rslora")}  # fmt: skip
    assert losses["rslora"] < losses["lora"]


def test_dora_magnitude_is_separate_from_direction():
    torch.manual_seed(0)
    ad = Adapter(nn.Linear(20, 12), r=4, method="dora")
    with torch.no_grad():
        ad.B.normal_()
        ad.m.mul_(3.0)
    Wm = ad.merged_weight()
    assert torch.allclose(Wm.norm(dim=1), ad.m, atol=1e-5)  # row norms are exactly m
    ad.m.data.mul_(2.0)  # scaling m only rescales, the direction is unchanged
    assert torch.allclose(ad.merged_weight(), 2.0 * Wm, atol=1e-5)


def test_vera_shares_frozen_random_matrices_across_same_shaped_layers():
    net = inject(_net(), ["0", "4"], "vera", r=8)  # both are Linear(32, 64)
    assert net[0].A.data_ptr() == net[4].A.data_ptr()
    assert not net[0].A.requires_grad and net[0].d.requires_grad


def test_loraplus_param_groups():
    net = inject(_net(), ["0", "2"], "lora", r=4)
    g = param_groups(net, 1e-3, loraplus_ratio=16)
    assert len(g) == 2 and g[1]["lr"] == 16e-3
    assert all(p.shape[1] == 4 for p in g[1]["params"])  # B is (out, r)


@pytest.mark.parametrize("method", METHODS)
def test_every_adapter_can_fit_a_target(method):
    net = _net()
    before = _train(inject(_net(), ["0", "2", "4", "6"], method, r=8), steps=1, lr=0.0)
    after = _train(inject(net, ["0", "2", "4", "6"], method, r=8), steps=300, lr=1e-2)
    assert after < 0.7 * before


def test_gsm8k_target_has_a_literal_boxed_answer():
    from peft_fs.answers import extract
    from peft_fs.train import target

    t = target("Half is <<4/2=2>>2." + chr(10) + "#### 1,000")
    assert chr(92) + "boxed{1000}" in t and "<<" not in t and extract(t) == "1000"
