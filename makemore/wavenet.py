"""A hierarchical (WaveNet-style) character-level model.

Instead of squashing the whole context into one wide layer, the context of
``block_size = 8`` characters is fused two-at-a-time through a tree of
``FlattenConsecutive`` + ``Linear`` + ``BatchNorm1d`` + ``Tanh`` blocks, as in
Karpathy's "makemore part 5" lecture.  This dilated-fusion structure is the core
idea behind WaveNet.

Run:
    python -m makemore.wavenet
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .data_utils import build_dataset, build_vocab, load_words, split_words

BLOCK_SIZE = 8
N_EMB = 24
N_HIDDEN = 128
MAX_STEPS = 20000
BATCH_SIZE = 32


class Linear:
    def __init__(self, fan_in, fan_out, bias=True, g=None):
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
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x):
        if self.training:
            # reduce over all but the last dim so this works for (N, C) and (N, T, C)
            dims = tuple(range(x.ndim - 1))
            xmean = x.mean(dims, keepdim=True)
            xvar = x.var(dims, keepdim=True)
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


class Embedding:
    def __init__(self, num_embeddings, embedding_dim, g=None):
        self.weight = torch.randn((num_embeddings, embedding_dim), generator=g)

    def __call__(self, IX):
        self.out = self.weight[IX]
        return self.out

    def parameters(self):
        return [self.weight]


class FlattenConsecutive:
    """Fuse ``n`` consecutive time-steps into the channel dimension."""

    def __init__(self, n):
        self.n = n

    def __call__(self, x):
        B, T, C = x.shape
        x = x.view(B, T // self.n, C * self.n)
        if x.shape[1] == 1:
            x = x.squeeze(1)
        self.out = x
        return self.out

    def parameters(self):
        return []


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        self.out = x
        return self.out

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


def build_model(vocab_size, seed=2147483647):
    g = torch.Generator().manual_seed(seed)
    model = Sequential([
        Embedding(vocab_size, N_EMB, g=g),
        FlattenConsecutive(2), Linear(N_EMB * 2, N_HIDDEN, bias=False, g=g), BatchNorm1d(N_HIDDEN), Tanh(),
        FlattenConsecutive(2), Linear(N_HIDDEN * 2, N_HIDDEN, bias=False, g=g), BatchNorm1d(N_HIDDEN), Tanh(),
        FlattenConsecutive(2), Linear(N_HIDDEN * 2, N_HIDDEN, bias=False, g=g), BatchNorm1d(N_HIDDEN), Tanh(),
        Linear(N_HIDDEN, vocab_size, g=g),
    ])
    with torch.no_grad():
        model.layers[-1].weight *= 0.1  # softer output at init
    parameters = model.parameters()
    for p in parameters:
        p.requires_grad = True
    return model, parameters


def set_training(model, flag):
    for layer in model.layers:
        if isinstance(layer, BatchNorm1d):
            layer.training = flag


@torch.no_grad()
def split_loss(model, X, Y):
    set_training(model, False)
    logits = model(X)
    loss = F.cross_entropy(logits, Y).item()
    set_training(model, True)
    return loss


def train(model, parameters, Xtr, Ytr, seed=42):
    g = torch.Generator().manual_seed(seed)
    lossi = []
    for i in range(MAX_STEPS):
        ix = torch.randint(0, Xtr.shape[0], (BATCH_SIZE,), generator=g)
        logits = model(Xtr[ix])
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


def main():
    words = load_words()
    stoi, itos = build_vocab(words)
    vocab_size = len(stoi)
    tr, va, te = split_words(words)
    Xtr, Ytr = build_dataset(tr, stoi, BLOCK_SIZE)
    Xva, Yva = build_dataset(va, stoi, BLOCK_SIZE)
    Xte, Yte = build_dataset(te, stoi, BLOCK_SIZE)

    model, parameters = build_model(vocab_size)
    print(f"number of parameters: {sum(p.nelement() for p in parameters)}")

    train(model, parameters, Xtr, Ytr)

    print(f"\ntrain loss {split_loss(model, Xtr, Ytr):.4f}")
    print(f"val   loss {split_loss(model, Xva, Yva):.4f}")
    print(f"test  loss {split_loss(model, Xte, Yte):.4f}")


if __name__ == "__main__":
    main()
