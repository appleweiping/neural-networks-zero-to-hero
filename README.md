# Neural Networks: Zero to Hero — from-scratch implementations

> micrograd, makemore, a GPT, and a BPE tokenizer, all built from scratch — an
> independent, from-scratch implementation of
> **Andrej Karpathy — "Neural Networks: Zero to Hero"**, part of a
> [csdiy.wiki](https://csdiy.wiki/) full-catalog build.

![status](https://img.shields.io/badge/status-complete-brightgreen)
![language](https://img.shields.io/badge/python-informational)
![license](https://img.shields.io/badge/license-MIT-blue)

## Overview

Karpathy's *Neural Networks: Zero to Hero* builds modern deep learning from the
ground up: a scalar autograd engine, a sequence of increasingly capable
character-level language models, a GPT, and a byte-pair-encoding tokenizer. This
repo re-implements every one of those projects **from scratch** (no `micrograd`,
`makemore`, or `minbpe` pip packages — only `torch`/`numpy`/`matplotlib`), runs
each one on real data, and reports the measured results below.

## Results (measured on CPU, Intel i7-12xxx, 16 threads, no GPU)

| Component | What it does | Result (measured) |
|---|---|---|
| **micrograd** | scalar autograd + MLP, SVM loss on two-moons | **100.0%** train accuracy, final loss 0.018 (337 params) |
| **bigram** | counting bigram char-LM over names.txt | avg NLL **2.4546** nats (≈ lecture's 2.45) |
| **mlp** | Bengio-2003 MLP char-LM | val loss **2.159**, test 2.160 (11,897 params) |
| **batchnorm_mlp** | MLP + from-scratch BatchNorm1d + Kaiming init | val loss **2.177**, test 2.176 |
| **wavenet** | hierarchical WaveNet-style char-LM | val loss **2.044**, test 2.040 (76,579 params) |
| **backprop_ninja** | manual backprop through MLP+BN+cross-entropy | **all 26 tensors match** torch autograd, maxdiff 0.0 |
| **gpt** | decoder-only Transformer on tiny-shakespeare | train loss **1.455**, val loss **1.661** (0.82 M params, 4000 iters) |
| **bpe** | BasicTokenizer + RegexTokenizer (BPE) | `decode(encode(text)) == text` ✓, ~2.17× compression |

**Figures & samples in [`results/`](results/):**
`micrograd_loss.png`, `micrograd_decision_boundary.png`, `gpt_sample.txt`, and
the raw training logs (`*_train.log`).

### micrograd two-moons

The scalar engine, driving a 2-layer MLP with an SVM max-margin loss, separates
the two moons perfectly:

![decision boundary](results/micrograd_decision_boundary.png)
![loss curve](results/micrograd_loss.png)

### GPT sample (tiny-shakespeare)

After 4000 CPU iterations the character-level model produces
Shakespeare-shaped verse — speaker labels, dialogue structure, plausible
morphology (full sample in [`results/gpt_sample.txt`](results/gpt_sample.txt)):

```
CORIOLANUS:
For Gods,I move multing on him;; let me at troty far
To lusty be the promicio treaclain'Is confie

LEONTES:
That, the hawd that houghty reven'd my soul!
I duke first he condoir that that asked me.

CRINY BOLINGBUGHAM:
I must I will dare her,
Do do return alone long
To for me, a worse of is natura of to their word?
```

### backprop_ninja

```
logprobs        | exact: True  | approximate: True  | maxdiff: 0.000e+00
...
W1              | exact: True  | approximate: True  | maxdiff: 0.000e+00
b1              | exact: True  | approximate: True  | maxdiff: 0.000e+00
emb             | exact: True  | approximate: True  | maxdiff: 0.000e+00
C               | exact: True  | approximate: True  | maxdiff: 0.000e+00

ALL MANUAL GRADIENTS MATCH PYTORCH: True
```

## Implemented components

- [x] **micrograd/engine.py** — `Value`: `+ - * / **`, `tanh`, `relu`, `exp`, `log`, reverse-mode `backward()` via topological sort.
- [x] **micrograd/nn.py** — `Module`, `Neuron`, `Layer`, `MLP`.
- [x] **micrograd/demo_moons.py** — manual two-moons dataset, SVM max-margin + L2 loss, loss + decision-boundary figures.
- [x] **makemore/bigram.py** — counting bigram model + sampling, avg NLL.
- [x] **makemore/mlp.py** — Bengio-2003 MLP char-LM, minibatch training, train/val/test loss + samples.
- [x] **makemore/batchnorm_mlp.py** — MLP with hand-written `Linear`/`BatchNorm1d`/`Tanh` + Kaiming init.
- [x] **makemore/wavenet.py** — hierarchical (WaveNet-style) fusion model.
- [x] **makemore/backprop_ninja.py** — full manual backward pass, asserted against PyTorch autograd.
- [x] **gpt/** — decoder-only Transformer (`model.py`, `train.py`, `sample.py`).
- [x] **bpe/tokenizer.py** — `BasicTokenizer` + `RegexTokenizer` with train/encode/decode/save/load.
- [x] **tests/** — grad-check vs torch, BPE roundtrip, makemore smoke tests.
- [x] **scripts/get_data.py** — downloads `names.txt` and tiny-shakespeare `input.txt`.

## Project structure

```
neural-networks-zero-to-hero/
├── micrograd/      engine.py · nn.py · demo_moons.py
├── makemore/       bigram · mlp · batchnorm_mlp · wavenet · backprop_ninja · data_utils
├── gpt/            model.py · train.py · sample.py
├── bpe/            tokenizer.py  (BasicTokenizer, RegexTokenizer)
├── tests/          test_micrograd · test_bpe · test_makemore
├── scripts/        get_data.py
├── results/        figures, samples, training logs (committed as evidence)
├── requirements.txt
└── README.md
```

## How to run

```bash
# Python 3.11. Reuse the shared csdiy env or install into your own:
python -m pip install -r requirements.txt

# 0) fetch the datasets (names.txt, tiny-shakespeare input.txt)
python scripts/get_data.py

# 1) micrograd — trains on two-moons, writes figures to results/
python -m micrograd.demo_moons

# 2) makemore family
python -m makemore.bigram           # bigram NLL + samples
python -m makemore.mlp              # Bengio MLP, train/val/test loss
python -m makemore.batchnorm_mlp    # + BatchNorm + Kaiming init
python -m makemore.wavenet          # hierarchical WaveNet-style model
python -m makemore.backprop_ninja   # manual backprop, asserts match vs torch

# 3) GPT on tiny-shakespeare — writes results/gpt_ckpt.pt + gpt_sample.txt
python -m gpt.train
python -m gpt.sample --tokens 500

# 4) BPE tokenizer demo (train + roundtrip + compression ratio)
python -m bpe.tokenizer

# tests
python -m pytest -q
```

## Verification

- **pytest**: 31 tests pass — a micrograd gradient-check against `torch.autograd`
  on a nontrivial expression, BPE roundtrip tests over ASCII/unicode/emoji for
  both tokenizers (including save/load), and makemore smoke tests (bigram NLL
  band, MLP loss decrease, and a softmax-cross-entropy manual-gradient check).
- **backprop_ninja** runs the full manual backward pass and asserts every one of
  26 gradient tensors matches PyTorch (max abs diff exactly 0).
- Every training run above was executed on this machine; the numbers in the
  Results table are the actual measured outputs, and the raw logs are saved in
  `results/*_train.log`.

## Tech stack

Python 3.11 · PyTorch 2.12 (CPU) · NumPy · Matplotlib · `regex` (GPT-4 split
pattern) · pytest. No GPU, no sklearn (the two-moons dataset is generated by
hand).

## Key ideas / what I learned

- **Reverse-mode autodiff** as a graph of scalar `Value`s: each op stores a local
  `_backward` closure; a topological sort then propagates gradients.
- **The bias/variance of char-LMs**: bigram (2.45) → MLP (2.16) → WaveNet (2.04),
  each architecture squeezing more context in a better-conditioned way.
- **Initialisation & normalisation**: Kaiming scaling and BatchNorm keep deep
  pre-activations from saturating — implemented `BatchNorm1d` from scratch.
- **Being a "backprop ninja"**: deriving the backward pass through softmax-CE and
  BatchNorm by hand, and proving it against autograd.
- **The Transformer**: scaled dot-product masked self-attention, multi-head
  concat, pre-LayerNorm residual blocks, and autoregressive generation.
- **Tokenization**: byte-level BPE, and why a GPT-style regex pre-split keeps
  merges from crossing word/number boundaries.

## Credits & license

Based on the **"Neural Networks: Zero to Hero"** lecture series by
**Andrej Karpathy** (and his `micrograd` / `makemore` / `nanoGPT` / `minbpe`
repos, which inspired the reference architectures). This repository is an
independent educational reimplementation; all course materials and datasets
belong to their original authors. Original code here is released under the
[MIT License](LICENSE).
