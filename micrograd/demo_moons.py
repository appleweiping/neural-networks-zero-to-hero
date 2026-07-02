"""Train the scalar-autograd :class:`~micrograd.nn.MLP` on a two-moons dataset.

The dataset is generated manually (no sklearn).  Training uses an SVM
max-margin ("hinge") loss with L2 regularisation, exactly as in Karpathy's
micrograd demo notebook.  Two figures are written to ``results/``:

  - ``micrograd_loss.png``            : loss + accuracy vs. step
  - ``micrograd_decision_boundary.png``: learned decision boundary over the data

Run:
    python -m micrograd.demo_moons
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless, never pops a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .engine import Value  # noqa: E402
from .nn import MLP  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"


def make_moons(n_samples: int = 100, noise: float = 0.1, seed: int = 0):
    """Generate the classic two-interleaving-half-circles dataset by hand.

    Returns ``X`` of shape (n, 2) and ``y`` in {-1, +1}.
    """
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out

    # outer moon (upper), label 0
    theta_out = np.linspace(0, np.pi, n_out)
    outer_x = np.cos(theta_out)
    outer_y = np.sin(theta_out)

    # inner moon (lower), label 1 -- shifted right and down
    theta_in = np.linspace(0, np.pi, n_in)
    inner_x = 1.0 - np.cos(theta_in)
    inner_y = 1.0 - np.sin(theta_in) - 0.5

    X = np.vstack(
        [np.c_[outer_x, outer_y], np.c_[inner_x, inner_y]]
    ).astype(np.float64)
    X += rng.normal(0.0, noise, X.shape)
    y = np.concatenate([np.zeros(n_out), np.ones(n_in)]).astype(np.int64)
    # map labels to -1 / +1 for the hinge loss
    y_pm = y * 2 - 1
    return X, y_pm


def loss(model: MLP, X: np.ndarray, y: np.ndarray, batch_size: int | None = None):
    """SVM max-margin loss + L2 regularisation over (a batch of) the data."""
    if batch_size is None:
        Xb, yb = X, y
    else:
        ri = np.random.permutation(X.shape[0])[:batch_size]
        Xb, yb = X[ri], y[ri]

    inputs = [[Value(xi) for xi in row] for row in Xb]
    scores = [model(inp) for inp in inputs]

    # hinge loss: max(0, 1 - y * score)
    losses = [(1 + -yi * sc).relu() for yi, sc in zip(yb, scores)]
    data_loss = sum(losses) * (1.0 / len(losses))

    # L2 regularisation
    alpha = 1e-4
    reg_loss = alpha * sum((p * p for p in model.parameters()), Value(0.0))
    total = data_loss + reg_loss

    accuracy = [(yi > 0) == (sc.data > 0) for yi, sc in zip(yb, scores)]
    return total, sum(accuracy) / len(accuracy)


def train(seed: int = 1337) -> Tuple[MLP, np.ndarray, np.ndarray, List[float], List[float]]:
    random.seed(seed)
    np.random.seed(seed)

    X, y = make_moons(n_samples=100, noise=0.1, seed=seed)
    model = MLP(2, [16, 16, 1])  # 2-layer MLP -> ~337 params
    print(f"model: {model}")
    print(f"number of parameters: {len(model.parameters())}")

    n_steps = 100
    loss_hist: List[float] = []
    acc_hist: List[float] = []

    for k in range(n_steps):
        total_loss, acc = loss(model, X, y)

        model.zero_grad()
        total_loss.backward()

        # simple SGD with a decaying learning rate
        lr = 1.0 - 0.9 * k / n_steps
        for p in model.parameters():
            p.data -= lr * p.grad

        loss_hist.append(total_loss.data)
        acc_hist.append(acc)
        if k % 10 == 0 or k == n_steps - 1:
            print(f"step {k:3d}  loss {total_loss.data:.4f}  acc {acc * 100:.1f}%")

    return model, X, y, loss_hist, acc_hist


def plot_curves(loss_hist: List[float], acc_hist: List[float]) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(loss_hist, color="tab:red", label="loss")
    ax1.set_xlabel("step")
    ax1.set_ylabel("loss", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax2 = ax1.twinx()
    ax2.plot([a * 100 for a in acc_hist], color="tab:blue", label="accuracy")
    ax2.set_ylabel("accuracy (%)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    plt.title("micrograd two-moons: loss & accuracy")
    fig.tight_layout()
    out = RESULTS / "micrograd_loss.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out}")


def plot_decision_boundary(model: MLP, X: np.ndarray, y: np.ndarray) -> None:
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = [model([Value(a), Value(b)]).data for a, b in grid]
    Z = (np.array(scores) > 0).reshape(xx.shape)

    fig = plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.35)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=30, cmap=plt.cm.Spectral, edgecolors="k")
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title("micrograd learned decision boundary")
    fig.tight_layout()
    out = RESULTS / "micrograd_decision_boundary.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    model, X, y, loss_hist, acc_hist = train()
    final_total, final_acc = loss(model, X, y)
    print(f"\nFINAL: loss {final_total.data:.4f}  accuracy {final_acc * 100:.1f}%")
    plot_curves(loss_hist, acc_hist)
    plot_decision_boundary(model, X, y)


if __name__ == "__main__":
    main()
