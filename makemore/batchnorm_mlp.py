"""MLP char-LM with a hidden layer, BatchNorm1d and Kaiming initialisation.

This follows the "makemore part 3" lecture: a deeper-friendly initialisation
(Kaiming/He scaling of the linear layer) plus a BatchNorm layer that keeps
pre-activations well-conditioned.  Custom ``Linear`` / ``BatchNorm1d`` / ``Tanh``
modules are implemented from scratch on top of raw tensors.

Run:
    python -m makemore.batchnorm_mlp
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .data_utils import build_dataset, build_vocab, load_words, split_words

BLOCK_SIZE = 3
N_EMB = 10
N_HIDDEN = 100
MAX_STEPS = 20000
BATCH_SIZE = 32


class Linear:
    def __init__(self, fan_in: int, fan_out: int, bias: bool = True, g=None):
        # Kaiming init: divide by sqrt(fan_in)
        self.weight = torch.randn((fan_in, fan_out), generator=g) / fan_in ** 0.5
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out = self.out + self.bias
        return self.out

    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])


class BatchNorm1d:
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        if self.training:
            xmean = x.mean(0, keepdim=True)
            xvar = x.var(0, keepdim=True)
        else:
            xmean = self.running_mean
            xvar = self.running_var
        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta
        if self.training:
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * xmean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * xvar
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]


class Tanh:
    def __call__(self, x):
        self.out = torch.tanh(x)
        return self.out

    def parameters(self):
        return []


def build_model(vocab_size: int, seed: int = 2147483647):
    g = torch.Generator().manual_seed(seed)
    C = torch.randn((vocab_size, N_EMB), generator=g)
    layers = [
        Linear(N_EMB * BLOCK_SIZE, N_HIDDEN, bias=False, g=g), BatchNorm1d(N_HIDDEN), Tanh(),
        Linear(N_HIDDEN, N_HIDDEN, bias=False, g=g), BatchNorm1d(N_HIDDEN), Tanh(),
        Linear(N_HIDDEN, vocab_size, bias=False, g=g), BatchNorm1d(vocab_size),
    ]
    # make the last layer less confident at init
    with torch.no_grad():
        layers[-1].gamma *= 0.1
    parameters = [C] + [p for layer in layers for p in layer.parameters()]
    for p in parameters:
        p.requires_grad = True
    return C, layers, parameters


def forward(C, layers, X):
    emb = C[X]
    x = emb.view(emb.shape[0], -1)
    for layer in layers:
        x = layer(x)
    return x


def set_training(layers, flag: bool) -> None:
    for layer in layers:
        if isinstance(layer, BatchNorm1d):
            layer.training = flag


@torch.no_grad()
def split_loss(C, layers, X, Y) -> float:
    set_training(layers, False)
    logits = forward(C, layers, X)
    loss = F.cross_entropy(logits, Y).item()
    set_training(layers, True)
    return loss


def train(C, layers, parameters, Xtr, Ytr, seed: int = 42) -> List[float]:
    g = torch.Generator().manual_seed(seed)
    lossi: List[float] = []
    for i in range(MAX_STEPS):
        ix = torch.randint(0, Xtr.shape[0], (BATCH_SIZE,), generator=g)
        logits = forward(C, layers, Xtr[ix])
        loss = F.cross_entropy(logits, Ytr[ix])
        for p in parameters:
            p.grad = None
        loss.backward()
        lr = 0.1 if i < 15000 else 0.01
        for p in parameters:
            p.data += -lr * p.grad
        lossi.append(loss.item())
        if i % 2000 == 0:
            print(f"step {i:5d}/{MAX_STEPS}  loss {loss.item():.4f}")
    return lossi


def main() -> None:
    words = load_words()
    stoi, itos = build_vocab(words)
    vocab_size = len(stoi)
    tr, va, te = split_words(words)
    Xtr, Ytr = build_dataset(tr, stoi, BLOCK_SIZE)
    Xva, Yva = build_dataset(va, stoi, BLOCK_SIZE)
    Xte, Yte = build_dataset(te, stoi, BLOCK_SIZE)

    C, layers, parameters = build_model(vocab_size)
    print(f"number of parameters: {sum(p.nelement() for p in parameters)}")

    train(C, layers, parameters, Xtr, Ytr)

    tr_loss = split_loss(C, layers, Xtr, Ytr)
    va_loss = split_loss(C, layers, Xva, Yva)
    te_loss = split_loss(C, layers, Xte, Yte)
    print(f"\ntrain loss {tr_loss:.4f}")
    print(f"val   loss {va_loss:.4f}")
    print(f"test  loss {te_loss:.4f}")


if __name__ == "__main__":
    main()
