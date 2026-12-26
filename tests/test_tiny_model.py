import torch
from model.config import ModelConfig
from model.model import CodeIntelligenceModel

def tiny_config():
    return ModelConfig(vocab_size=128, num_layers=2, hidden_size=64,
                       num_attention_heads=4, num_kv_heads=2,
                       intermediate_size=128, max_seq_len=32)

def test_forward_and_loss():
    model = CodeIntelligenceModel(tiny_config())
    x = torch.randint(0, 128, (2, 12))
    result = model(x, labels=x)
    assert result["logits"].shape == (2, 12, 128)
    assert result["loss"].ndim == 0
    assert torch.isfinite(result["loss"])

def test_backward():
    model = CodeIntelligenceModel(tiny_config())
    x = torch.randint(0, 128, (2, 12))
    loss = model(x, labels=x)["loss"]
    loss.backward()
    assert model.tok_embeddings.weight.grad is not None

def test_parameter_count_matches_instantiated_tiny_model():
    cfg = tiny_config()
    model = CodeIntelligenceModel(cfg)
    assert model.count_parameters() == cfg.expected_parameter_count()
