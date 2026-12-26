from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 98304
    num_layers: int = 37
    hidden_size: int = 3072
    num_attention_heads: int = 24
    num_kv_heads: int = 8
    intermediate_size: int = 8192
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    qk_norm: bool = False
    attn_logit_softcap: float = 0.0
    final_logit_softcap: float = 0.0
    z_loss_weight: float = 0.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    initializer_range: float = 0.02
    residual_init_scale: bool = False

    def __post_init__(self):
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_kv_heads:
            raise ValueError("num_attention_heads must be divisible by num_kv_heads")
        if (self.hidden_size // self.num_attention_heads) % 2:
            raise ValueError("head dimension must be even for RoPE")
        if self.intermediate_size <= 0 or self.num_layers <= 0:
            raise ValueError("layer and intermediate dimensions must be positive")
        if self.rope_scaling_factor < 1.0:
            raise ValueError("rope_scaling_factor must be >= 1.0")
        if self.attn_logit_softcap < 0.0 or self.final_logit_softcap < 0.0:
            raise ValueError("softcap values must be >= 0.0")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def expected_parameter_count(self) -> int:
        h = self.hidden_size
        q = self.num_attention_heads * self.head_dim
        kv = self.num_kv_heads * self.head_dim
        d = self.intermediate_size
        block = h * q + h * kv + h * kv + q * h + h * d + h * d + d * h
        if self.qk_norm:
            # Per-head RMSNorm scale vectors on Q and K
            block += 2 * self.head_dim
        embeddings = self.vocab_size * h
        norms = self.num_layers * 2 * h + h
        output = 0 if self.tie_embeddings else self.vocab_size * h
        return self.num_layers * block + embeddings + norms + output

    @classmethod
    def v2_4b(cls) -> "ModelConfig":
        """Upgraded 4.027B architecture with QK-Norm, long-context RoPE, soft-capping, and Z-loss."""
        return cls(
            vocab_size=98304,
            num_layers=37,
            hidden_size=3072,
            num_attention_heads=24,
            num_kv_heads=8,
            intermediate_size=8192,
            max_seq_len=16384,
            rope_theta=500000.0,
            rope_scaling_factor=1.0,
            rms_norm_eps=1e-5,
            tie_embeddings=True,
            qk_norm=True,
            attn_logit_softcap=0.0,  # Keep 0.0 on GPU to stay on fast Flash/SDPA kernel
            final_logit_softcap=30.0,
            z_loss_weight=1e-4,
            attention_dropout=0.0,
            residual_dropout=0.0,
            initializer_range=0.02,
            residual_init_scale=True,
        )

    @classmethod
    def tiny_100k(cls, upgraded: bool = True, vocab_size: int = 256) -> "ModelConfig":
        """~100K parameter test configuration for fast iteration and ablation."""
        return cls(
            vocab_size=vocab_size,
            num_layers=4,
            hidden_size=48,
            num_attention_heads=4,
            num_kv_heads=2,
            intermediate_size=128,
            max_seq_len=256,
            rope_theta=10000.0,
            tie_embeddings=True,
            qk_norm=upgraded,
            final_logit_softcap=30.0 if upgraded else 0.0,
            z_loss_weight=1e-4 if upgraded else 0.0,
            residual_init_scale=upgraded,
        )

    @classmethod
    def tiny_1m(cls, upgraded: bool = True, vocab_size: int = 1024) -> "ModelConfig":
        """~1M parameter test configuration for fast scaling validation."""
        return cls(
            vocab_size=vocab_size,
            num_layers=6,
            hidden_size=128,
            num_attention_heads=4,
            num_kv_heads=2,
            intermediate_size=320,
            max_seq_len=512,
            rope_theta=10000.0,
            tie_embeddings=True,
            qk_norm=upgraded,
            final_logit_softcap=30.0 if upgraded else 0.0,
            z_loss_weight=1e-4 if upgraded else 0.0,
            residual_init_scale=upgraded,
        )
