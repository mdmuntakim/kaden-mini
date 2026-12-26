import math
import torch
from torch import nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()
        variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        return x_norm.to(input_dtype) * self.weight


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device,
    scaling_factor: float = 1.0,
):
    """Build split-half RoPE cosine/sine cache with optional linear position scaling."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32) / float(scaling_factor)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def _apply_rotary_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2] -> zero repeat_interleave overhead
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[None, None, :, :].to(dtype=x.dtype)
    s = sin[None, None, :, :].to(dtype=x.dtype)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def apply_rotary_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Apply rotary position embeddings to query and key tensors."""
    return _apply_rotary_half(q, cos, sin), _apply_rotary_half(k, cos, sin)


class KVCache:
    """Lightweight pre-allocated per-layer KV cache for O(T) autoregressive decoding."""

    def __init__(self, num_layers: int, max_batch_size: int, max_seq_len: int,
                 num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: torch.device):
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.k_cache = [
            torch.zeros(max_batch_size, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros(max_batch_size, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.seq_pos = 0

    def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        b, _, t, _ = k.shape
        end_pos = start_pos + t
        if end_pos > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {end_pos} > max_seq_len {self.max_seq_len}")
        self.k_cache[layer_idx][:b, :, start_pos:end_pos, :] = k
        self.v_cache[layer_idx][:b, :, start_pos:end_pos, :] = v
        return self.k_cache[layer_idx][:b, :, :end_pos, :], self.v_cache[layer_idx][:b, :, :end_pos, :]


class GroupedQueryAttention(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        h = config.hidden_size
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.attention_dropout
        self.attn_logit_softcap = config.attn_logit_softcap
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)
        if config.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def _softcapped_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool):
        if self.num_heads != self.num_kv_heads:
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        cap = self.attn_logit_softcap
        scores = torch.tanh(scores / cap) * cap
        if is_causal and q.shape[2] > 1:
            t_q, t_k = q.shape[2], k.shape[2]
            mask = torch.triu(
                torch.ones(t_q, t_k, device=q.device, dtype=torch.bool),
                diagonal=t_k - t_q + 1,
            )
            scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.training and self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout, training=True)
        return torch.matmul(attn, v)

    def forward(self, x, cos, sin, kv_cache: KVCache | None = None, start_pos: int = 0):
        b, t, h = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rotary_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos)
            is_causal = (t > 1)
        else:
            is_causal = True

        if self.attn_logit_softcap > 0.0:
            y = self._softcapped_attention(q, k, v, is_causal=is_causal)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=is_causal,
                dropout_p=self.dropout if self.training else 0.0,
                enable_gqa=(self.num_heads != self.num_kv_heads),
            )
        y = y.transpose(1, 2).contiguous().view(b, t, h)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        h, d = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(h, d, bias=False)
        self.up_proj = nn.Linear(h, d, bias=False)
        self.down_proj = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config, layer_idx: int = 0):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)
        self.residual_dropout = config.residual_dropout

    def forward(self, x, cos, sin, kv_cache: KVCache | None = None, start_pos: int = 0):
        x = x + F.dropout(
            self.attention(self.attention_norm(x), cos, sin, kv_cache=kv_cache, start_pos=start_pos),
            p=self.residual_dropout,
            training=self.training,
        )
        x = x + F.dropout(
            self.mlp(self.ffn_norm(x)),
            p=self.residual_dropout,
            training=self.training,
        )
        return x
