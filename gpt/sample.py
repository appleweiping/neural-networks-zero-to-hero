"""Load a trained GPT checkpoint and generate text.

Run:
    python -m gpt.sample [--tokens 500] [--ckpt results/gpt_ckpt.pt]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPT, GPTConfig  # noqa: F401 - GPTConfig needed for unpickling

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "results" / "gpt_ckpt.pt"))
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    # weights_only=False: the checkpoint bundles the GPTConfig dataclass and the
    # stoi/itos vocab dicts, not just tensors. This is a trusted, locally-produced
    # file (written by gpt/train.py), so unpickling it is safe here.
    ckpt = torch.load(args.ckpt, weights_only=False, map_location="cpu")
    cfg = ckpt["config"]
    itos = ckpt["itos"]

    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    context = torch.zeros((1, 1), dtype=torch.long)
    ids = model.generate(context, max_new_tokens=args.tokens)[0].tolist()
    print("".join(itos[i] for i in ids))


if __name__ == "__main__":
    main()
