"""Zero-dependency pure-Python byte-level BPE tokenizer for hwad1 (100K NumPy runtime).

First 256 token IDs are raw UTF-8 bytes (0..255), guaranteeing lossless byte fallback
with zero <unk> tokens. Learned merges (IDs 256..vocab_size-1) collapse common English
words, suffixes, and punctuation so a 100K-parameter model sees far more context per
window and learns grammar instead of character-by-character spelling.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path


class PureBPE:
    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._merge_rank: dict[tuple[int, int], int] = {m: i for i, m in enumerate(self.merges)}
        self._vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._vocab.append(self._vocab[a] + self._vocab[b])

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, min_freq: int = 3) -> "PureBPE":
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte fallback")
        ids = list(text.encode("utf-8"))
        merges: list[tuple[int, int]] = []
        n_merges = vocab_size - 256

        for step in range(n_merges):
            counts = Counter(zip(ids, ids[1:]))
            if not counts:
                break
            pair, freq = counts.most_common(1)[0]
            if freq < min_freq:
                break
            new_id = 256 + len(merges)
            # Fast single-pass merge
            out: list[int] = []
            i = 0
            n = len(ids)
            p0, p1 = pair
            while i < n:
                if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
            merges.append(pair)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        if not self.merges or len(ids) < 2:
            return ids
        while len(ids) >= 2:
            # Find lowest-rank (earliest learned) merge pair present
            best_pair = None
            best_rank = len(self._merge_rank)
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self._merge_rank.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            new_id = 256 + best_rank
            p0, p1 = best_pair
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        vlen = len(self._vocab)
        for tid in ids:
            if 0 <= tid < vlen:
                raw.extend(self._vocab[tid])
        return raw.decode("utf-8", errors="replace")

    def to_gguf_fields(self) -> tuple[list[str], list[str]]:
        """Serialize vocab tokens and merges into GGUF-compatible string arrays."""
        tokens = []
        for b in self._vocab:
            try:
                tokens.append(b.decode("ascii"))
            except UnicodeDecodeError:
                tokens.append("".join(f"<0x{x:02X}>" for x in b))
        merges_str = [f"{a} {b}" for a, b in self.merges]
        return tokens, merges_str

    @classmethod
    def from_gguf_merges(cls, merges_str: list[str]) -> "PureBPE":
        merges: list[tuple[int, int]] = []
        for s in merges_str:
            a, b = s.split()
            merges.append((int(a), int(b)))
        return cls(merges)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PureBPE":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([tuple(m) for m in data["merges"]])
