"""Character-level *bigram* language model over ``data/names.txt``.

Two equivalent formulations are implemented:
  1. a pure counting model (build the 27x27 bigram count matrix, normalise),
  2. sampling from that model.

The model quality is reported as the average negative log-likelihood (NLL) over
the whole dataset, which for this data lands at ~2.45 nats -- the number quoted
in Karpathy's lecture.

Run:
    python -m makemore.bigram
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch

DATA = Path(__file__).resolve().parent.parent / "data" / "names.txt"


def load_words() -> List[str]:
    return DATA.read_text(encoding="utf-8").splitlines()


def build_vocab(words: List[str]):
    chars = sorted(set("".join(words)))
    stoi: Dict[str, int] = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0  # start/end token
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def build_counts(words: List[str], stoi: Dict[str, int]) -> torch.Tensor:
    n = len(stoi)
    N = torch.zeros((n, n), dtype=torch.int32)
    for w in words:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            N[stoi[ch1], stoi[ch2]] += 1
    return N


def counts_to_probs(N: torch.Tensor, smoothing: float = 1.0) -> torch.Tensor:
    P = (N.float() + smoothing)
    P /= P.sum(dim=1, keepdim=True)
    return P


def average_nll(words: List[str], P: torch.Tensor, stoi: Dict[str, int]) -> float:
    log_likelihood = 0.0
    n = 0
    for w in words:
        chs = ["."] + list(w) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            prob = P[stoi[ch1], stoi[ch2]]
            log_likelihood += torch.log(prob).item()
            n += 1
    return -log_likelihood / n


def sample(P: torch.Tensor, itos: Dict[int, str], n_samples: int = 10, seed: int = 2147483647) -> List[str]:
    g = torch.Generator().manual_seed(seed)
    out: List[str] = []
    for _ in range(n_samples):
        ix = 0
        name = []
        while True:
            p = P[ix]
            ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
            if ix == 0:
                break
            name.append(itos[ix])
        out.append("".join(name))
    return out


def main() -> None:
    words = load_words()
    print(f"{len(words)} names loaded")
    stoi, itos = build_vocab(words)
    N = build_counts(words, stoi)
    P = counts_to_probs(N, smoothing=1.0)

    nll = average_nll(words, P, stoi)
    print(f"average negative log-likelihood: {nll:.4f} nats")

    print("\nsamples from the bigram model:")
    for name in sample(P, itos, n_samples=10):
        print("  ", name)


if __name__ == "__main__":
    main()
