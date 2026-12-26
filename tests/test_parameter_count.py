from model.config import ModelConfig

def test_exact_4027b_parameter_budget():
    cfg = ModelConfig()
    assert cfg.num_layers == 37
    assert cfg.hidden_size == 3072
    assert cfg.num_attention_heads == 24
    assert cfg.num_kv_heads == 8
    assert cfg.intermediate_size == 8192
    assert cfg.vocab_size == 98304
    assert cfg.expected_parameter_count() == 4_026_762_240
