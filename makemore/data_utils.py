"""Shared data preparation for the makemore MLP-family models."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

DATA = Path(__file__).resolve().parent.parent / "data" / "names.txt"


def load_words() -> List[str]:
    return DATA.read_text(encoding="utf-8").splitlines()


def build_vocab(words: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    chars = sorted(set("".join(words)))
    stoi: Dict[str, int] = {s: i + 1 for i, s in enumerate(chars)}
    stoi["."] = 0
    itos = {i: s for s, i in stoi.items()}
    return stoi, itos


def build_dataset(
    words: List[str], stoi: Dict[str, int], block_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (X, Y) where X is (n, block_size) context indices and Y the next
    character index."""
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in list(w) + ["."]:
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


def split_words(words: List[str], seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    import random

    random.seed(seed)
    words = words[:]
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]
