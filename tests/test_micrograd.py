"""Gradient check: compare micrograd's scalar autograd against torch autograd on
a nontrivial expression, and sanity-check a tiny MLP forward/backward."""
import random

import torch

from micrograd.engine import Value
from micrograd.nn import MLP


def test_value_matches_torch_on_complex_expression():
    # Build the same expression in micrograd and in torch, compare data + grads.
    a = Value(-4.0)
    b = Value(2.0)
    c = a + b
    d = a * b + b ** 3
    c = c + c + 1
    c = c + 1 + c + (-a)
    d = d + d * 2 + (b + a).relu()
    d = d + 3 * d + (b - a).relu()
    e = c - d
    f = e ** 2
    g = f / 2.0
    g = g + 10.0 / f
    g = g + (a * b).tanh() + (a * c).exp() * 0.001
    g.backward()
    amg, bmg, gmg = a, b, g

    ta = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    tb = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
    tc = ta + tb
    td = ta * tb + tb ** 3
    tc = tc + tc + 1
    tc = tc + 1 + tc + (-ta)
    td = td + td * 2 + (tb + ta).relu()
    td = td + 3 * td + (tb - ta).relu()
    te = tc - td
    tf = te ** 2
    tg = tf / 2.0
    tg = tg + 10.0 / tf
    tg = tg + (ta * tb).tanh() + (ta * tc).exp() * 0.001
    tg.backward()

    tol = 1e-6
    assert abs(gmg.data - tg.item()) < tol, (gmg.data, tg.item())
    assert abs(amg.grad - ta.grad.item()) < tol, (amg.grad, ta.grad.item())
    assert abs(bmg.grad - tb.grad.item()) < tol, (bmg.grad, tb.grad.item())


def test_sanity_check_simple():
    x = Value(1.5)
    y = (x * 3 + x ** 2).tanh()
    y.backward()

    tx = torch.tensor([1.5], dtype=torch.double, requires_grad=True)
    ty = (tx * 3 + tx ** 2).tanh()
    ty.backward()

    assert abs(y.data - ty.item()) < 1e-9
    assert abs(x.grad - tx.grad.item()) < 1e-9


def test_mlp_forward_and_backward_runs():
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5]]
    ys = [1.0, -1.0]
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys))
    model.zero_grad()
    loss.backward()
    # backprop must reach the graph: at least some params get a nonzero grad
    # (with ReLU, individual dead units can legitimately have zero gradient).
    grads = [p.grad for p in model.parameters()]
    assert any(g != 0.0 for g in grads)
    assert len(model.parameters()) == (3 * 4 + 4) + (4 * 4 + 4) + (4 * 1 + 1)

    # and one gradient descent step must reduce the loss
    loss_before = loss.data
    for p in model.parameters():
        p.data -= 0.01 * p.grad
    new_loss = sum((model(x) - y) ** 2 for x, y in zip(xs, ys))
    assert new_loss.data < loss_before
