from pathlib import Path
import yaml

from scripts.scaling_estimator import build_tier_estimate


def test_100m_model_and_training_budget():
    cfg = yaml.safe_load(Path("configs/tiers/04_100m.yaml").read_text())
    plan = build_tier_estimate(cfg)
    assert 99_000_000 <= plan["total_params"] <= 101_000_000
    assert plan["active_params"] == plan["total_params"]
    assert plan["target_tokens"] >= 20 * plan["total_params"]
    assert cfg["max_seq_len"] == 2048
    assert 61_000 <= (plan["target_tokens"] + 16 * 2048 - 1) // (16 * 2048) <= 62_000


def test_gradient_accumulation_is_exposed():
    source = Path("scripts/train_pytorch_tier.py").read_text()
    assert "--grad-accum-steps" in source
    assert "args.grad_accum_steps" in source


def test_shard_builder_persists_exact_tokenizer(tmp_path):
    from scripts.prepare_shards import build_shards
    from tokenizer.numpy_bpe import PureBPE

    source = tmp_path / "sample.txt"
    source.write_text(("Reasoning requires careful steps and clear evidence.\n\n" * 80), encoding="utf-8")
    out = tmp_path / "shards"
    manifest = build_shards([source], out, vocab_size=512)
    tokenizer_path = out / "tokenizer.json"
    assert tokenizer_path.exists()
    assert manifest["tokenizer"] == str(tokenizer_path)
    assert PureBPE.load(tokenizer_path).vocab_size == manifest["vocab_size"]
