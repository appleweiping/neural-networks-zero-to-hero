"""Train the character-level GPT on tiny-shakespeare (``data/input.txt``).

CPU-scale but real: n_layer=4, n_head=4, n_embd=128, block_size=64, a few
thousand iterations.  Saves the checkpoint to ``results/gpt_ckpt.pt`` and a
generated text sample to ``results/gpt_sample.txt``.

Run:
    python -m gpt.train
"""
from __future__ import annotations

from pathlib import Path

import torch

from .model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "input.txt"
RESULTS = ROOT / "results"

# ---- hyperparameters (CPU-scale, real) -------------------------------------
BLOCK_SIZE = 64
BATCH_SIZE = 32
MAX_ITERS = 4000
EVAL_INTERVAL = 500
EVAL_ITERS = 100
LEARNING_RATE = 3e-4
N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.1
SEED = 1337


def get_batch(data: torch.Tensor, split_data, batch_size: int, block_size: int, device):
    ix = torch.randint(len(split_data) - block_size, (batch_size,))
    x = torch.stack([split_data[i:i + block_size] for i in ix])
    y = torch.stack([split_data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, device):
    out = {}
    model.eval()
    for name, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(data, data, BATCH_SIZE, BLOCK_SIZE, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main() -> None:
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS.mkdir(parents=True, exist_ok=True)

    text = DATA.read_text(encoding="utf-8")
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[c] for c in s]

    def decode(ids):
        return "".join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"device={device}  vocab_size={vocab_size}  chars={len(text)}")

    cfg = GPTConfig(
        vocab_size=vocab_size, block_size=BLOCK_SIZE, n_layer=N_LAYER,
        n_head=N_HEAD, n_embd=N_EMBD, dropout=DROPOUT,
    )
    model = GPT(cfg).to(device)
    print(f"{model.num_params() / 1e6:.3f} M parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for it in range(MAX_ITERS + 1):
        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
            losses = estimate_loss(model, train_data, val_data, device)
            print(f"step {it:4d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        xb, yb = get_batch(train_data, train_data, BATCH_SIZE, BLOCK_SIZE, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # save checkpoint + a generated sample
    ckpt = {"model": model.state_dict(), "config": cfg, "stoi": stoi, "itos": itos}
    torch.save(ckpt, RESULTS / "gpt_ckpt.pt")
    print(f"saved checkpoint -> {RESULTS / 'gpt_ckpt.pt'}")

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    out = decode(model.generate(context, max_new_tokens=1000)[0].tolist())
    (RESULTS / "gpt_sample.txt").write_text(out, encoding="utf-8")
    print(f"saved sample -> {RESULTS / 'gpt_sample.txt'}")
    print("\n----- SAMPLE -----")
    print(out[:500])


if __name__ == "__main__":
    main()
