"""The Bengio et al. (2003) MLP character-level language model.

Context of ``block_size`` characters -> embedding lookup -> concat -> tanh
hidden layer -> softmax over the vocabulary.  Trained with minibatch SGD; we
report train / validation loss and sample a few names.

Run:
    python -m makemore.mlp
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn.functional as F

from .data_utils import build_dataset, build_vocab, load_words, split_words

BLOCK_SIZE = 3
N_EMB = 10
N_HIDDEN = 200
MAX_STEPS = 20000
BATCH_SIZE = 32


def build_model(vocab_size: int, seed: int = 2147483647):
    g = torch.Generator().manual_seed(seed)
    C = torch.randn((vocab_size, N_EMB), generator=g)
    # Kaiming-ish scaling for the input->hidden weights, small biases
    W1 = torch.randn((N_EMB * BLOCK_SIZE, N_HIDDEN), generator=g) * (5 / 3) / (N_EMB * BLOCK_SIZE) ** 0.5
    b1 = torch.randn(N_HIDDEN, generator=g) * 0.01
    W2 = torch.randn((N_HIDDEN, vocab_size), generator=g) * 0.01
    b2 = torch.randn(vocab_size, generator=g) * 0.0
    params = [C, W1, b1, W2, b2]
    for p in params:
        p.requires_grad = True
    return params


def forward(params, X: torch.Tensor) -> torch.Tensor:
    C, W1, b1, W2, b2 = params
    emb = C[X]  # (n, block, n_emb)
    h = torch.tanh(emb.view(emb.shape[0], -1) @ W1 + b1)
    logits = h @ W2 + b2
    return logits


@torch.no_grad()
def split_loss(params, X: torch.Tensor, Y: torch.Tensor) -> float:
    logits = forward(params, X)
    return F.cross_entropy(logits, Y).item()


def train(params, Xtr, Ytr, seed: int = 42) -> List[float]:
    g = torch.Generator().manual_seed(seed)
    lossi: List[float] = []
    for i in range(MAX_STEPS):
        ix = torch.randint(0, Xtr.shape[0], (BATCH_SIZE,), generator=g)
        logits = forward(params, Xtr[ix])
        loss = F.cross_entropy(logits, Ytr[ix])
        for p in params:
            p.grad = None
        loss.backward()
        lr = 0.1 if i < 15000 else 0.01
        for p in params:
            p.data += -lr * p.grad
        lossi.append(loss.item())
        if i % 2000 == 0:
            print(f"step {i:5d}/{MAX_STEPS}  loss {loss.item():.4f}")
    return lossi


@torch.no_grad()
def sample(params, itos, n_samples: int = 10, seed: int = 2147483647) -> List[str]:
    C, W1, b1, W2, b2 = params
    g = torch.Generator().manual_seed(seed + 10)
    out: List[str] = []
    for _ in range(n_samples):
        name = []
        context = [0] * BLOCK_SIZE
        while True:
            emb = C[torch.tensor([context])]
            h = torch.tanh(emb.view(1, -1) @ W1 + b1)
            logits = h @ W2 + b2
            probs = F.softmax(logits, dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            if ix == 0:
                break
            name.append(itos[ix])
        out.append("".join(name))
    return out


def main() -> None:
    words = load_words()
    stoi, itos = build_vocab(words)
    vocab_size = len(stoi)
    tr, va, te = split_words(words)
    Xtr, Ytr = build_dataset(tr, stoi, BLOCK_SIZE)
    Xva, Yva = build_dataset(va, stoi, BLOCK_SIZE)
    Xte, Yte = build_dataset(te, stoi, BLOCK_SIZE)
    print(f"train {tuple(Xtr.shape)}  val {tuple(Xva.shape)}  test {tuple(Xte.shape)}")

    params = build_model(vocab_size)
    n_params = sum(p.nelement() for p in params)
    print(f"number of parameters: {n_params}")

    train(params, Xtr, Ytr)

    tr_loss = split_loss(params, Xtr, Ytr)
    va_loss = split_loss(params, Xva, Yva)
    te_loss = split_loss(params, Xte, Yte)
    print(f"\ntrain loss {tr_loss:.4f}")
    print(f"val   loss {va_loss:.4f}")
    print(f"test  loss {te_loss:.4f}")

    print("\nsamples from the MLP model:")
    for name in sample(params, itos):
        print("  ", name)


if __name__ == "__main__":
    main()
