from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from benchmarks.tiny_benchmark_numpy import TinyTransformerNP
from scripts.export_gguf import write_gguf
from scripts.tbin_io import read_tbin, convert_gguf_to_tbin_v11
from scripts.train_hwad_10m_grammar import _encode_pairs
from tokenizer.numpy_bpe import PureBPE
from tbin.spec import Codec


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="models/hwad-10m-q4.tbin")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--sequence-length", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=0.00008)
    ap.add_argument("--output-prefix", default="models/hwad-10m-finetuned")
    args = ap.parse_args()
    if args.steps < 1 or args.sequence_length < 8 or args.sequence_length > 128:
        raise SystemExit("Invalid steps or sequence length")

    repo = Path(__file__).resolve().parent.parent
    base = Path(args.base_model)
    if not base.is_absolute():
        base = repo / base
    metadata, weights = read_tbin(base, verify_checksums=True)
    bpe = PureBPE.from_gguf_merges(metadata["tokenizer.ggml.merges"])
    model = TinyTransformerNP(
        vocab_size=int(metadata["ci.vocab_size"]),
        num_layers=int(metadata["llama.block_count"]),
        hidden_size=int(metadata["llama.embedding_length"]),
        num_heads=int(metadata["llama.attention.head_count"]),
        intermediate_size=int(metadata["llama.feed_forward_length"]),
        max_seq_len=int(metadata["llama.context_length"]),
        variant=str(metadata.get("ci.variant", "upgraded")),
        seed=42,
    )
    if set(model.params) != set(weights):
        raise ValueError("Base model tensors do not match this trainer architecture")
    for name in model.params:
        if model.params[name].shape != weights[name].shape:
            raise ValueError(f"Shape mismatch for {name}")
    model.params = {name: np.asarray(weights[name], dtype=np.float32).copy() for name in model.params}

    train_rows = load_rows(repo / "data" / "hwad_10m_train_pairs.jsonl")
    val_rows = load_rows(repo / "data" / "hwad_10m_val_pairs.jsonl")
    tx, ty, tm = _encode_pairs(train_rows, bpe, model.max_T)
    vx, vy, vm = _encode_pairs(val_rows, bpe, model.max_T)
    seq = args.sequence_length
    tx, ty, tm = tx[:, :seq], ty[:, :seq], tm[:, :seq]
    vx, vy, vm = vx[:, :seq], vy[:, :seq], vm[:, :seq]

    groups = {domain: np.array([i for i, row in enumerate(train_rows) if row.get("domain") == domain], dtype=np.int64)
              for domain in ("english", "english_grammar", "code")}
    if any(len(indices) == 0 for indices in groups.values()):
        raise ValueError("Training data must contain English, grammar, and code examples")
    domain_weights = {"english": 0.25, "english_grammar": 0.30, "code": 0.45}
    rng = np.random.default_rng(73021)
    first = {k: np.zeros_like(v) for k, v in model.params.items()}
    second = {k: np.zeros_like(v) for k, v in model.params.items()}
    best_val = float("inf")
    best_params = {k: v.copy() for k, v in model.params.items()}
    history = []
    started = time.perf_counter()

    def evaluate() -> tuple[float, dict[str, float]]:
        domain_losses = {}
        total_loss = 0.0
        total_tokens = 0
        for domain in ("english", "english_grammar", "code"):
            indices = [i for i, row in enumerate(val_rows) if row.get("domain", "english") == domain]
            weighted = 0.0
            count_total = 0
            for offset in range(0, len(indices), 4):
                batch_ids = np.asarray(indices[offset:offset + 4], dtype=np.int64)
                if len(batch_ids) == 0:
                    continue
                loss, _, _ = model.forward_backward(vx[batch_ids], vy[batch_ids], compute_grads=False, loss_mask=vm[batch_ids])
                count = int(np.sum(vm[batch_ids]))
                weighted += float(loss) * count
                count_total += count
            if count_total:
                domain_losses[domain] = weighted / count_total
                total_loss += weighted
                total_tokens += count_total
        return total_loss / max(1, total_tokens), domain_losses

    initial_val, initial_domains = evaluate()
    print(f"Initial validation CE={initial_val:.6f} domains={initial_domains}", flush=True)
    for step in range(1, args.steps + 1):
        ids = []
        for _ in range(args.batch_size):
            domain = rng.choice(list(domain_weights), p=list(domain_weights.values()))
            ids.append(int(rng.choice(groups[domain])))
        ids = np.asarray(ids, dtype=np.int64)
        train_loss, _, grads = model.forward_backward(tx[ids], ty[ids], z_loss_w=1e-5, compute_grads=True, loss_mask=tm[ids])
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        clip = min(1.0, 1.0 / max(norm, 1e-12))
        progress = (step - 1) / max(1, args.steps - 1)
        lr = args.learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        b1, b2 = 1.0 - 0.9 ** step, 1.0 - 0.95 ** step
        for name, param in model.params.items():
            grad = grads[name] * clip
            first[name] = 0.9 * first[name] + 0.1 * grad
            second[name] = 0.95 * second[name] + 0.05 * grad * grad
            decay = 0.002 * param if param.ndim >= 2 else 0.0
            param -= lr * ((first[name] / b1) / (np.sqrt(second[name] / b2) + 1e-8) + decay)
        if step % 20 == 0 or step == args.steps:
            val_ce, domains = evaluate()
            history.append({"step": step, "train_ce": float(train_loss), "val_ce": val_ce, "domain_val_ce": domains})
            print(f"Step {step}/{args.steps}: train={float(train_loss):.5f} val={val_ce:.5f} domains={domains}", flush=True)
            if val_ce < best_val:
                best_val = val_ce
                best_params = {k: v.copy() for k, v in model.params.items()}

    model.params = best_params
    final_val, final_domains = evaluate()
    tokens, merges = bpe.to_gguf_fields()
    prefix = Path(args.output_prefix)
    if not prefix.is_absolute():
        prefix = repo / prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    gguf_path = prefix.with_suffix(".gguf")
    tbin_path = prefix.with_name(prefix.name + "-q4.tbin")
    output_meta = {
        "general.name": "hwad", "general.architecture": "llama", "ci.variant": "upgraded",
        "ci.experiment": "hwad-10m-domain-balanced-finetune", "ci.params": model.count_params(),
        "ci.steps": args.steps, "ci.val_ce": float(final_val),
        "ci.parent_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
        "ci.vocab_size": bpe.vocab_size, "ci.training_method": "domain-balanced continued SFT with full validation and early selection",
        "llama.block_count": model.L, "llama.embedding_length": model.H,
        "llama.attention.head_count": model.nH, "llama.feed_forward_length": model.I,
        "llama.context_length": model.max_T, "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
    }
    write_gguf(gguf_path, output_meta, model.params)
    converted = convert_gguf_to_tbin_v11(gguf_path, tbin_path, quant="q4_0", codec=Codec.ZLIB_BLOCK, alignment=64)
    report = {
        "parameters": model.count_params(), "steps": args.steps, "initial_validation_ce": initial_val,
        "final_validation_ce": final_val, "domain_validation_ce": final_domains,
        "train_pairs": len(train_rows), "validation_pairs": len(val_rows),
        "domain_weights": domain_weights, "history": history, "tbin": converted,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    prefix.with_name(prefix.name + "-metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
