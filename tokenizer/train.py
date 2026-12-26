import argparse, json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

SPECIAL = [
    "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>",
    "<|assistant|>", "<|tool|>", "<|code|>", "<|language_c|>",
    "<|language_cpp|>", "<|language_java|>", "<|language_kotlin|>",
    "<|language_python|>", "<|repo|>", "<|file|>", "<|path|>",
    "<|diagnostic|>", "<|test|>", "<|test_pass|>", "<|test_fail|>",
    "<|patch|>", "<|endofturn|>", "<|fim_prefix|>", "<|fim_middle|>",
    "<|fim_suffix|>"
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocab-size", type=int, default=98304)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()
    source = Path(args.input)
    paths = sorted(p for p in source.rglob("*.txt") if p.is_file())
    if not paths:
        raise SystemExit(f"No .txt files found under {source}")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>", byte_fallback=True))
    tok.normalizer = None
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True
    )
    tok.train([str(p) for p in paths], trainer)
    tok.save(str(out / "tokenizer.json"))
    special_ids = {s: tok.token_to_id(s) for s in SPECIAL}
    (out / "special_tokens.json").write_text(json.dumps(special_ids, indent=2), encoding="utf-8")
    manifest = {
        "vocab_size_requested": args.vocab_size,
        "vocab_size_actual": tok.get_vocab_size(),
        "files": len(paths),
        "special_tokens": special_ids,
        "algorithm": "byte-level BPE",
        "byte_fallback": True
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
