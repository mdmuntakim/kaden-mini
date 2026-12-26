"""Tokenize, clean, decontaminate, and write uint32 .bin training shards with provenance manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from scripts.data_pipeline import clean_and_decontaminate
from tokenizer.numpy_bpe import PureBPE


def build_shards(
    input_files: list[Path],
    out_dir: Path,
    eval_texts: list[str] | None = None,
    vocab_size: int = 1024,
    val_ratio: float = 0.1,
) -> dict:
    raw_docs: list[str] = []
    for fp in input_files:
        text = fp.read_text(encoding="utf-8", errors="replace")
        raw_docs.extend([b.strip() for b in text.split("\n\n") if b.strip()])

    kept, stats = clean_and_decontaminate(raw_docs, eval_texts=eval_texts or [], min_chars=15, decontam_n=6)
    joined = "\n\n".join(kept)
    bpe = PureBPE.train(joined[:60000], vocab_size=vocab_size, min_freq=2)
    ids = np.array(bpe.encode(joined), dtype=np.uint32)

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = out_dir / "tokenizer.json"
    bpe.save(tokenizer_path)
    split_idx = max(1, int(len(ids) * (1.0 - val_ratio)))
    train_ids, val_ids = ids[:split_idx], ids[split_idx:]
    train_path = out_dir / "train_000.bin"
    val_path = out_dir / "val_000.bin"
    train_ids.tofile(train_path)
    val_ids.tofile(val_path)

    manifest = {
        "vocab_size": bpe.vocab_size,
        "tokenizer": str(tokenizer_path),
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "train_shard": str(train_path),
        "val_shard": str(val_path),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
        "clean_stats": stats.__dict__,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Clean, tokenize, and shard text into uint32 .bin files")
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out-dir", default="data/shards")
    ap.add_argument("--vocab-size", type=int, default=1024)
    args = ap.parse_args()
    man = build_shards([Path(p) for p in args.input], Path(args.out_dir), vocab_size=args.vocab_size)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
