"""Smoke tests for makemore: bigram NLL and a short MLP training step, plus a
mini backprop-ninja gradient check so CI proves the manual gradients."""
import torch
import torch.nn.functional as F

from makemore import bigram
from makemore import mlp as mlp_mod
from makemore.data_utils import build_dataset, build_vocab


def test_bigram_nll_near_expected():
    words = bigram.load_words()
    stoi, itos = bigram.build_vocab(words)
    N = bigram.build_counts(words, stoi)
    P = bigram.counts_to_probs(N)
    nll = bigram.average_nll(words[:5000], P, stoi)
    # the full-dataset NLL is ~2.45; a 5k subset stays in a tight band
    assert 2.3 < nll < 2.6, nll


def test_bigram_sampling_shapes():
    words = bigram.load_words()
    stoi, itos = bigram.build_vocab(words)
    P = bigram.counts_to_probs(bigram.build_counts(words, stoi))
    samples = bigram.sample(P, itos, n_samples=5)
    assert len(samples) == 5
    assert all(isinstance(s, str) for s in samples)


def test_mlp_training_reduces_loss():
    words = bigram.load_words()[:2000]
    stoi, _ = build_vocab(words)
    X, Y = build_dataset(words, stoi, mlp_mod.BLOCK_SIZE)
    params = mlp_mod.build_model(len(stoi))

    def loss_now():
        return F.cross_entropy(mlp_mod.forward(params, X), Y).item()

    start = loss_now()
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        ix = torch.randint(0, X.shape[0], (32,), generator=g)
        loss = F.cross_entropy(mlp_mod.forward(params, X[ix]), Y[ix])
        for p in params:
            p.grad = None
        loss.backward()
        for p in params:
            p.data += -0.1 * p.grad
    end = loss_now()
    assert end < start, (start, end)


def test_backprop_ninja_gradients_match_torch():
    """A compact version of makemore.backprop_ninja: a single manual gradient
    (dlogits through softmax-cross-entropy) must match autograd exactly."""
    torch.manual_seed(0)
    n, vocab = 16, 27
    logits = torch.randn(n, vocab, requires_grad=True)
    Y = torch.randint(0, vocab, (n,))

    loss = F.cross_entropy(logits, Y)
    loss.backward()

    # manual dlogits = softmax(logits); subtract 1 at the target; average over n
    probs = F.softmax(logits, dim=1)
    dlogits = probs.clone()
    dlogits[range(n), Y] -= 1
    dlogits /= n

    assert torch.allclose(dlogits, logits.grad, atol=1e-7)
