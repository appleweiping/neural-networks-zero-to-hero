"""Byte-Pair-Encoding tokenizers, from scratch.

Two tokenizers, following Karpathy's ``minbpe`` lecture:

  - :class:`BasicTokenizer`  -- BPE directly over the UTF-8 byte stream.
  - :class:`RegexTokenizer`  -- GPT-style regex pre-splitting so merges never
    cross word/number/punctuation boundaries, then BPE within each chunk.

Both support ``train`` / ``encode`` / ``decode`` / ``save`` / ``load`` and the
core round-trip invariant ``decode(encode(text)) == text``.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import regex as re

# The GPT-4 split pattern (from tiktoken / cl100k_base).
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


def get_stats(ids: List[int], counts: Dict[Tuple[int, int], int] | None = None) -> Dict[Tuple[int, int], int]:
    """Count consecutive pairs. Optionally accumulate into an existing dict."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: List[int], pair: Tuple[int, int], idx: int) -> List[int]:
    """Replace every consecutive occurrence of ``pair`` with the token ``idx``."""
    new_ids: List[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def _replace_control_characters(s: str) -> str:
    chars = []
    for ch in s:
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)
        else:
            chars.append(f"\\u{ord(ch):04x}")
    return "".join(chars)


def render_token(t: bytes) -> str:
    return _replace_control_characters(t.decode("utf-8", errors="replace"))


class Tokenizer:
    """Base class holding merges, vocab, save/load and the common decode path."""

    def __init__(self) -> None:
        self.merges: Dict[Tuple[int, int], int] = {}
        self.pattern: str = ""
        self.special_tokens: Dict[str, int] = {}
        self.vocab: Dict[int, bytes] = self._build_vocab()

    def _build_vocab(self) -> Dict[int, bytes]:
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

    # subclasses implement train/encode/decode
    def train(self, text: str, vocab_size: int, verbose: bool = False):  # pragma: no cover
        raise NotImplementedError

    def encode(self, text: str) -> List[int]:  # pragma: no cover
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:  # pragma: no cover
        raise NotImplementedError

    # -- persistence -----------------------------------------------------
    def save(self, prefix: str) -> None:
        """Write ``<prefix>.model`` (machine) and ``<prefix>.vocab`` (human)."""
        model_file = prefix + ".model"
        with open(model_file, "w", encoding="utf-8") as f:
            f.write("minbpe v1\n")
            f.write(f"{self.pattern}\n")
            f.write(f"{len(self.special_tokens)}\n")
            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")
            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")

        vocab_file = prefix + ".vocab"
        inverted = {idx: pair for pair, idx in self.merges.items()}
        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                s = render_token(token)
                if idx in inverted:
                    idx0, idx1 = inverted[idx]
                    f.write(f"[{render_token(self.vocab[idx0])}][{render_token(self.vocab[idx1])}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")

    def load(self, model_file: str) -> None:
        assert model_file.endswith(".model")
        merges: Dict[Tuple[int, int], int] = {}
        special_tokens: Dict[str, int] = {}
        idx = 256
        with open(model_file, "r", encoding="utf-8") as f:
            version = f.readline().strip()
            assert version == "minbpe v1", version
            self.pattern = f.readline().strip()
            num_special = int(f.readline().strip())
            for _ in range(num_special):
                special, special_idx = f.readline().split()
                special_tokens[special] = int(special_idx)
            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()


class BasicTokenizer(Tokenizer):
    """BPE straight over the UTF-8 byte stream (no regex pre-splitting)."""

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size >= 256
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        merges: Dict[Tuple[int, int], int] = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r}) had {stats[pair]} occurrences")

        self.merges = merges
        self.vocab = vocab

    def encode(self, text: str) -> List[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            # merge the pair with the lowest merge index (earliest learned) first
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: List[int]) -> str:
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        return text_bytes.decode("utf-8", errors="replace")


class RegexTokenizer(Tokenizer):
    """BPE with a GPT-style regex pre-split, plus optional special tokens."""

    def __init__(self, pattern: str | None = None) -> None:
        super().__init__()
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.special_tokens = {}
        self.inverse_special_tokens: Dict[int, str] = {}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        text_chunks = re.findall(self.compiled_pattern, text)
        ids = [list(ch.encode("utf-8")) for ch in text_chunks]

        merges: Dict[Tuple[int, int], int] = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats: Dict[Tuple[int, int], int] = {}
            for chunk_ids in ids:
                get_stats(chunk_ids, stats)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r}) had {stats[pair]} occurrences")

        self.merges = merges
        self.vocab = vocab

    def register_special_tokens(self, special_tokens: Dict[str, int]) -> None:
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}
        self.vocab = self._build_vocab()

    def _encode_chunk(self, text_bytes: bytes) -> List[int]:
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode ignoring any special tokens."""
        text_chunks = re.findall(self.compiled_pattern, text)
        ids: List[int] = []
        for chunk in text_chunks:
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, allowed_special: str = "none_raise") -> List[int]:
        special: Dict[str, int]
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            assert all(tok not in text for tok in self.special_tokens)
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special} not understood")

        if not special:
            return self.encode_ordinary(text)

        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        special_chunks = re.split(special_pattern, text)
        ids: List[int] = []
        for part in special_chunks:
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: List[int]) -> str:
        part_bytes: List[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(part_bytes).decode("utf-8", errors="replace")


def _demo() -> None:
    text = (Path(__file__).resolve().parent.parent / "data" / "input.txt").read_text(encoding="utf-8")[:20000]
    for cls in (BasicTokenizer, RegexTokenizer):
        tok = cls()
        tok.train(text, vocab_size=512)
        enc = tok.encode(text) if cls is BasicTokenizer else tok.encode(text)
        dec = tok.decode(enc)
        ratio = len(text.encode("utf-8")) / len(enc)
        print(f"{cls.__name__}: vocab=512  tokens={len(enc)}  compression={ratio:.2f}x  roundtrip={dec == text}")


if __name__ == "__main__":
    _demo()
