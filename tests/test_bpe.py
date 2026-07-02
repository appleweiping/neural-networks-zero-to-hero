"""BPE round-trip and behaviour tests for both tokenizers."""
import tempfile
from pathlib import Path

import pytest

from bpe.tokenizer import BasicTokenizer, RegexTokenizer, get_stats, merge

# A few strings that exercise ASCII, unicode, emoji and whitespace.
TEST_STRINGS = [
    "",
    "hello world!!!? (안녕하세요!) lol123 😉",
    "The quick brown fox jumps over the lazy dog.",
    "aaabdaaabac",
    "   spaces\tand\nnewlines   ",
]

TRAIN_TEXT = (
    "The quick brown fox jumps over the lazy dog. " * 20
    + "aaabdaaabac " * 10
    + "hello world hello there hello again "
)


def test_merge_helper():
    assert merge([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]


def test_get_stats_helper():
    stats = get_stats([1, 2, 1, 2, 3])
    assert stats[(1, 2)] == 2
    assert stats[(2, 1)] == 1


@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
@pytest.mark.parametrize("text", TEST_STRINGS)
def test_roundtrip_untrained(cls, text):
    # With no merges learned, encode/decode is still identity over raw bytes.
    tok = cls()
    assert tok.decode(tok.encode(text)) == text


@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
@pytest.mark.parametrize("text", TEST_STRINGS)
def test_roundtrip_trained(cls, text):
    tok = cls()
    tok.train(TRAIN_TEXT, vocab_size=256 + 40)
    assert tok.decode(tok.encode(text)) == text


def test_basic_wikipedia_example():
    # Karpathy's canonical example: "aaabdaaabac" with 3 merges -> length 5.
    tok = BasicTokenizer()
    tok.train("aaabdaaabac", vocab_size=256 + 3)
    ids = tok.encode("aaabdaaabac")
    assert len(ids) == 5
    assert tok.decode(ids) == "aaabdaaabac"


def test_save_and_load_roundtrip():
    tok = RegexTokenizer()
    tok.train(TRAIN_TEXT, vocab_size=256 + 40)
    text = "hello world 😉 the quick brown fox"
    ids_before = tok.encode(text)
    with tempfile.TemporaryDirectory() as d:
        prefix = str(Path(d) / "model")
        tok.save(prefix)
        tok2 = RegexTokenizer()
        tok2.load(prefix + ".model")
    ids_after = tok2.encode(text)
    assert ids_before == ids_after
    assert tok2.decode(ids_after) == text
