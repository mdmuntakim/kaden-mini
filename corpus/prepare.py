import argparse, json, hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

def iter_documents(root):
    for path in sorted(Path(root).rglob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if text.strip():
            yield path, text

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--sequence-length", type=int, default=4096)
    p.add_argument("--shard-tokens", type=int, default=10_000_000)
    args = p.parse_args()
    tok = Tokenizer.from_file(args.tokenizer)
    eos = tok.token_to_id("<|eos|>")
    if eos is None:
        raise SystemExit("Tokenizer must contain <|eos|>")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    buffer = []
    seen = set()
    docs = 0
    shards = []
    for path, text in iter_documents(args.input):
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ids = tok.encode(text).ids
        if not ids:
            continue
        buffer.extend(ids)
        buffer.append(eos)
        docs += 1
        while len(buffer) >= args.shard_tokens:
            chunk = np.asarray(buffer[:args.shard_tokens], dtype=np.uint32)
            name = f"train-{len(shards):05d}.bin"
            chunk.tofile(out / name)
            shards.append({"file": name, "tokens": int(chunk.size)})
            buffer = buffer[args.shard_tokens:]
    if buffer:
        chunk = np.asarray(buffer, dtype=np.uint32)
        name = f"train-{len(shards):05d}.bin"
        chunk.tofile(out / name)
        shards.append({"file": name, "tokens": int(chunk.size)})
    manifest = {"documents": docs, "shards": shards, "sequence_length": args.sequence_length,
                "dtype": "uint32", "deduplication": "exact-document-sha256"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
