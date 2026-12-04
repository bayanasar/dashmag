#!/usr/bin/env python3
"""Record the regression heads' losses and their gradients from torch, for the tests that hold
dash-mag's `loss::regression` to them.

Requires torch and numpy (the CPU build of torch is enough). Usage, from the repository's root:

    python tools/record_regression_losses.py

writes crates/dash-mag/tests/fixtures/regression_torch.json: per case the f32 inputs (the
predictions or logits, the targets with `null` for a masked frame, the cotangent `d_out`), the
options, and in float64, evaluated from those inputs, the loss and its gradient with respect to
the predictions or logits, with beside each element the magnitude its roundings are counted
against (dash-mag's tests/regression.rs says how).

- Elementwise cases: torch's `nn.L1Loss`, `nn.MSELoss` and `nn.HuberLoss(delta)` with the case's
  reduction, applied to the frames with a target; under `none` each masked frame's row is 0.
- Binned cases: the reference written here in torch, `F.cross_entropy` on each row's target bin
  plus `lambda` times the elementwise loss of the softmax's expectation over the bins' values
  against the target, the expectation not detached; and beside its gradient the gradient with
  the expectation detached, which the tests tell it from. The bins' edges, values and each row's
  bin are recorded as computed here, in float64 as dash-contract's `Bins` computes them, the bin
  as `np.digitize` gives it with the end bins open; the bins' start, width or edges, and the
  edges and values computed, also as each float64's bits, an integer, which a reader takes
  exactly.

The inputs are drawn by torch's generator from a fixed seed, so a rerun writes the same file.
"""
import json
import math
import os
import struct

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "crates/dash-mag/tests/fixtures/regression_torch.json")
UNIT = 2.0**-24

# name: loss, delta, reduction, n, dim, masked frames, ties (frames whose target is the
# prediction, or the prediction plus or minus delta)
ELEMENTWISE = {
    "l1_mean": ("l1", None, "mean", 8, 2, [1, 4, 5], [0, 6]),
    "l1_sum": ("l1", None, "sum", 7, 3, [2], [3]),
    "l1_none": ("l1", None, "none", 6, 2, [0, 3], [5]),
    "mse_mean": ("mse", None, "mean", 9, 2, [2, 7], [4]),
    "mse_sum": ("mse", None, "sum", 5, 1, [], [1]),
    "mse_none": ("mse", None, "none", 7, 2, [6], []),
    "huber_mean": ("huber", 1.0, "mean", 10, 2, [0, 9], [3, 5]),
    "huber_sum": ("huber", 0.5, "sum", 8, 3, [4], [2, 6]),
    "huber_none": ("huber", 0.25, "none", 6, 2, [1], [0, 4]),
}

# name: bins, value, lambda, loss, delta, reduction, n, dim, masked frames, logit scale
BINNED = {
    "binned_mse_centre_mean": (
        {"start": -1.5, "width": 0.25, "count": 12}, "centre", 1.0, "mse", None, "mean",
        10, 2, [3, 7, 8], 2.0,
    ),
    "binned_l1_lower_edge_sum": (
        {"start": -math.pi / 2, "width": math.pi / 36, "count": 36}, "lower_edge", 0.5, "l1",
        None, "sum", 8, 2, [0], 1.5,
    ),
    "binned_huber_explicit_none": (
        {"edges": [-2.0, -1.0, -0.5, 0.0, 0.25, 0.75, 1.5, 3.0]}, "centre", 2.0, "huber", 0.5,
        "none", 7, 3, [2, 5], 1.0,
    ),
    "binned_l2cs_gaze360_mean": (
        {"start": -180.0, "width": 4.0, "count": 90}, "lower_edge", 1.0, "mse", None, "mean",
        6, 2, [4], 3.0,
    ),
    "binned_cross_entropy_alone_mean": (
        {"start": 0.0, "width": 1.0, "count": 5}, "centre", 0.0, "l1", None, "mean",
        6, 1, [1], 2.0,
    ),
}


def bits(x):
    """A float64's bits, as an integer: a JSON reader need not parse decimals to the last bit."""
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def flat(t):
    return [float(v) for v in torch.as_tensor(t).reshape(-1)]


def elementwise_loss(loss, delta, reduction):
    if loss == "l1":
        return nn.L1Loss(reduction=reduction)
    if loss == "mse":
        return nn.MSELoss(reduction=reduction)
    return nn.HuberLoss(reduction=reduction, delta=delta)


def derivative(loss, delta, d):
    """|l'(d)|, 0 where d is 0 as torch's gradient is there, and the Lipschitz constant of l'."""
    if loss == "l1":
        return (d != 0).double(), 0.0
    if loss == "mse":
        return 2 * d.abs(), 2.0
    return torch.clamp(d.abs(), max=delta), 1.0


def edges_of(bins):
    if "edges" in bins:
        return [float(e) for e in bins["edges"]]
    start, width, count = bins["start"], bins["width"], bins["count"]
    # As dash-contract computes them: `start + k * width` in f64.
    return [start + float(k) * width for k in range(count + 1)]


def values_of(edges, value):
    if value == "centre":
        return [(a + b) / 2.0 for a, b in zip(edges, edges[1:])]
    return edges[:-1]


def bin_of(edges, y):
    # The bin whose lower edge is the last at or below y, the end bins open.
    return int(min(max(np.digitize(y, edges) - 1, 0), len(edges) - 2))


def elementwise_case(gen, loss, delta, reduction, n, dim, masked, ties):
    pred = torch.randn((n, dim), generator=gen, dtype=torch.float32)
    target = (pred + torch.randn((n, dim), generator=gen) * 1.2).float()
    for i in ties:
        # Exact ties, and differences of exactly delta, where Huber's branches meet.
        target[i, 0] = pred[i, 0]
        if delta is not None and dim > 1:
            pred[i, 1] = 0.375
            target[i, 1] = 0.375 - delta
            assert float(pred[i, 1].double() - target[i, 1].double()) == delta
    present = [i for i in range(n) if i not in masked]
    rows = torch.tensor(present, dtype=torch.long)
    d_out = (
        torch.ones(()) if reduction != "none"
        else torch.randn((n, dim), generator=gen, dtype=torch.float32)
    )

    x = pred.double().requires_grad_()
    y = target.double()[rows]
    fn = elementwise_loss(loss, delta, reduction)
    picked = fn(x[rows], y)
    if reduction == "none":
        out = torch.zeros((n, dim), dtype=torch.float64).index_put((rows,), picked)
    else:
        out = picked
    (grad,) = torch.autograd.grad(out, [x], d_out.double())

    # The magnitudes: each element's loss is held to a few roundings of itself, the reduced loss
    # to the sum's terms and a few of their sum, each gradient element to a few of itself.
    d = (x.detach()[rows] - y)
    each = elementwise_loss(loss, delta, "none")(x.detach()[rows], y)
    count = len(present) * dim
    if reduction == "mean":
        out_magnitude = [float(each.sum()) / count]
    elif reduction == "sum":
        out_magnitude = [float(each.sum())]
    else:
        out_magnitude = flat(torch.zeros((n, dim), dtype=torch.float64).index_put((rows,), each))
    slope, _ = derivative(loss, delta, d)
    weight = torch.zeros((n, dim), dtype=torch.float64)
    if reduction == "none":
        weight[rows] = d_out.double()[rows].abs()
    else:
        weight[rows] = 1.0 / count if reduction == "mean" else 1.0
    grad_magnitude = weight.clone()
    grad_magnitude[rows] = weight[rows] * slope
    targets = [None if i in masked else flat(target[i]) for i in range(n)]
    return dict(
        kind="elementwise",
        loss=loss,
        delta=delta,
        reduction=reduction,
        shape=[n, dim],
        pred=flat(pred),
        targets=targets,
        d_out=flat(d_out),
        out=flat(out.detach()),
        out_magnitude=out_magnitude,
        grad=flat(grad),
        grad_magnitude=flat(grad_magnitude),
    )


def binned_reference(z, rows, classes, y, values, lam, loss, delta, reduction, n, dim, detach):
    zp = z[rows]
    k = zp.shape[-1]
    ce = F.cross_entropy(zp.reshape(-1, k), classes.reshape(-1), reduction="none").reshape(
        zp.shape[:-1]
    )
    expectation = (F.softmax(zp, dim=-1) * values).sum(-1)
    if detach:
        expectation = expectation.detach()
    reg = elementwise_loss(loss, delta, "none")(expectation, y)
    each = ce + lam * reg
    if reduction == "mean":
        return each.mean()
    if reduction == "sum":
        return each.sum()
    return torch.zeros((n, dim), dtype=torch.float64).index_put((rows,), each)


def binned_case(gen, bins, value, lam, loss, delta, reduction, n, dim, masked, scale):
    edges = edges_of(bins)
    values = values_of(edges, value)
    k = len(edges) - 1
    logits = (torch.randn((n, dim, k), generator=gen) * scale).float()
    low, high = edges[0], edges[-1]
    span = high - low
    target = (low + (torch.rand((n, dim), generator=gen, dtype=torch.float64) * 1.1 - 0.05)
              * span).float()
    present = [i for i in range(n) if i not in masked]
    # A target on an inner edge and one on the last, where the bins' rule decides.
    target[present[0], 0] = torch.tensor(edges[k // 2], dtype=torch.float64).float()
    target[present[-1], dim - 1] = torch.tensor(high, dtype=torch.float64).float()
    rows = torch.tensor(present, dtype=torch.long)
    y = target.double()[rows]
    classes = torch.tensor(
        [[bin_of(edges, float(v)) for v in row] for row in y], dtype=torch.long
    )
    d_out = (
        torch.ones(()) if reduction != "none"
        else torch.randn((n, dim), generator=gen, dtype=torch.float32)
    )
    v = torch.tensor(values, dtype=torch.float64)

    def run(detach):
        z = logits.double().requires_grad_()
        out = binned_reference(
            z, rows, classes, y, v, lam, loss, delta, reduction, n, dim, detach
        )
        (grad,) = torch.autograd.grad(out, [z], d_out.double())
        return out.detach(), grad

    out, grad = run(False)
    _, grad_detached = run(True)

    # The magnitudes (dash-mag's tests/regression.rs derives them), per row with a target.
    zp = logits.double()[rows]
    lse = torch.logsumexp(zp, -1)
    p = F.softmax(zp, -1)
    sigma = 1.0 + lse.abs() + 2.0 * zp.abs().amax(-1)
    a = (p * v.abs()).sum(-1)
    expectation = (p * v).sum(-1)
    dd = expectation - y
    l = elementwise_loss(loss, delta, "none")(expectation, y)
    ce = lse - zp.gather(-1, classes[..., None]).squeeze(-1)
    slope, lipschitz = derivative(loss, delta, dd)
    e = sigma * a + dd.abs()
    if loss == "l1":
        # The gradient's sign is sure: the expectation's error is far below its distance from y.
        assert bool((dd.abs() > 1e3 * (2 * k + 12) * UNIT * e).all()), "an L1 row too near y"
    row_value = sigma + ce + lam * (slope * e + l)
    count = len(present) * dim
    if reduction == "mean":
        out_magnitude = [float(row_value.sum()) / count]
    elif reduction == "sum":
        out_magnitude = [float(row_value.sum())]
    else:
        out_magnitude = flat(
            torch.zeros((n, dim), dtype=torch.float64).index_put((rows,), row_value)
        )
    if reduction == "none":
        weight = d_out.double()[rows].abs()
    else:
        weight = torch.full(y.shape, 1.0 / count if reduction == "mean" else 1.0,
                            dtype=torch.float64)
    onehot = F.one_hot(classes, k).double()
    per_logit = onehot + p * (
        (sigma * (1.0 + lam * slope * a))[..., None]
        + lam * (v.abs() + a[..., None]) * (slope * sigma + lipschitz * e)[..., None]
    )
    grad_magnitude = torch.zeros((n, dim, k), dtype=torch.float64)
    grad_magnitude[rows] = weight[..., None] * per_logit
    targets = [None if i in masked else flat(target[i]) for i in range(n)]
    return dict(
        kind="binned",
        loss=loss,
        delta=delta,
        reduction=reduction,
        bins=bins,
        bins_bits={k: [bits(e) for e in v] if k == "edges" else bits(v)
                   for k, v in bins.items() if k != "count"},
        value=value,
        **{"lambda": lam},
        shape=[n, dim, k],
        edges_bits=[bits(e) for e in edges],
        values_bits=[bits(v) for v in values],
        classes=flat(classes),
        logits=flat(logits),
        targets=targets,
        d_out=flat(d_out),
        out=flat(out),
        out_magnitude=out_magnitude,
        grad=flat(grad),
        grad_detached=flat(grad_detached),
        grad_magnitude=flat(grad_magnitude),
    )


def main():
    gen = torch.Generator().manual_seed(2026_12_04)
    cases = {}
    for name, spec in ELEMENTWISE.items():
        cases[name] = elementwise_case(gen, *spec)
    for name, spec in BINNED.items():
        cases[name] = binned_case(gen, *spec)
    record = {
        "what": "the regression heads' losses, L1, MSE and Huber as torch's and binned "
        "regression as written here in torch, and their gradients, with the magnitudes each "
        "element's roundings are counted against",
        "source": f"torch {torch.__version__}, CPU: the losses evaluated in float64 from float32 "
        "inputs, gradients by torch.autograd.grad with the cotangent d_out",
        "cases": cases,
    }
    with open(OUT, "w") as f:
        json.dump(record, f)
        f.write("\n")
    print(f"regression: {len(cases)} cases to {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
