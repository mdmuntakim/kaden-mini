from pathlib import Path

from scripts.scaling_estimator import build_tier_estimate
import yaml


def test_10m_tier_is_actually_about_ten_million_parameters():
    cfg_path = Path(__file__).parents[1] / "configs" / "tiers" / "03_10m.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    estimate = build_tier_estimate(cfg)
    assert 9_900_000 <= estimate["total_params"] <= 10_100_000
    assert estimate["active_params"] == estimate["total_params"]
    assert estimate["max_seq_len"] >= 1024
