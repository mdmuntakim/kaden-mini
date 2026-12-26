import math
from typing import Callable
import torch
from torch import nn
import torch.nn.functional as F
from .layers import RMSNorm, TransformerBlock, KVCache, build_rope_cache


class CodeIntelligenceModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        if config.tie_embeddings:
            self.output = None
        else:
            self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._rope_cache = None
        self.apply(self._init_weights)
        if config.residual_init_scale:
            resid_std = config.initializer_range / math.sqrt(2 * config.num_layers)
            for layer in self.layers:
                nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=resid_std)
                nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def count_parameters(self, trainable_only=True):
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def get_optimizer_param_groups(self, weight_decay: float):
        """Exclude 1D norms/biases from weight decay (prevents norm shrinkage)."""
        decay_params = []
        no_decay_params = []
        seen = set()
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim < 2 or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def rope(self, seq_len: int, device, start_pos: int = 0):
        needed = start_pos + seq_len
        if (
            self._rope_cache is None
            or self._rope_cache[0].shape[0] < needed
            or self._rope_cache[0].device != device
        ):
            self._rope_cache = build_rope_cache(
                max(needed, self.config.max_seq_len),
                self.config.head_dim,
                self.config.rope_theta,
                device,
                scaling_factor=self.config.rope_scaling_factor,
            )
        return (
            self._rope_cache[0][start_pos:needed],
            self._rope_cache[1][start_pos:needed],
        )

    def create_kv_cache(self, batch_size: int = 1, max_seq_len: int | None = None,
                        dtype: torch.dtype | None = None, device: torch.device | None = None) -> KVCache:
        if max_seq_len is None:
            max_seq_len = self.config.max_seq_len
        if dtype is None:
            dtype = self.tok_embeddings.weight.dtype
        if device is None:
            device = self.tok_embeddings.weight.device
        return KVCache(
            num_layers=self.config.num_layers,
            max_batch_size=batch_size,
            max_seq_len=max_seq_len,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            dtype=dtype,
            device=device,
        )

    def forward(self, input_ids, labels=None, kv_cache: KVCache | None = None, start_pos: int = 0):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        seq_len = input_ids.shape[1]
        if start_pos + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sequence position {start_pos + seq_len} exceeds configured max_seq_len {self.config.max_seq_len}"
            )
        x = self.tok_embeddings(input_ids)
        cos, sin = self.rope(seq_len, input_ids.device, start_pos=start_pos)
        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache=kv_cache, start_pos=start_pos)
        x = self.norm(x)
        weight = self.tok_embeddings.weight if self.output is None else self.output.weight
        logits = F.linear(x, weight)
        if self.config.final_logit_softcap > 0.0:
            cap = self.config.final_logit_softcap
            logits = torch.tanh(logits / cap) * cap

        loss = None
        z_loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same [batch, sequence] shape as input_ids")
            flat_logits = logits.contiguous().view(-1, self.config.vocab_size)
            flat_labels = labels.contiguous().view(-1)
            ce_loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100)
            loss = ce_loss
            if self.config.z_loss_weight > 0.0:
                valid = flat_labels != -100
                if valid.any():
                    lse = torch.logsumexp(flat_logits[valid].float(), dim=-1)
                    z_loss = self.config.z_loss_weight * (lse.pow(2).mean())
                    loss = ce_loss + z_loss
        return {"logits": logits, "loss": loss, "z_loss": z_loss}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        eos_token_ids: list[int] | None = None,
        use_kv_cache: bool = True,
        on_token: Callable[[int], None] | None = None,
    ) -> torch.Tensor:
        """Fast autoregressive generation with KV-cache, top-k/top-p sampling, and stop tokens."""
        was_training = self.training
        self.eval()
        try:
            if prompt_ids.ndim == 1:
                prompt_ids = prompt_ids.unsqueeze(0)
            b, t = prompt_ids.shape
            device = prompt_ids.device
            total_len = min(self.config.max_seq_len, t + max_new_tokens)
            max_gen = total_len - t
            if max_gen <= 0:
                return prompt_ids

            eos_set = set(eos_token_ids or [])
            generated = prompt_ids.clone()
            cache = self.create_kv_cache(batch_size=b, max_seq_len=total_len, device=device) if use_kv_cache else None

            if use_kv_cache:
                out = self.forward(prompt_ids, kv_cache=cache, start_pos=0)
                logits = out["logits"][:, -1, :]
                cur_pos = t
            else:
                logits = None
                cur_pos = t

            for _ in range(max_gen):
                if not use_kv_cache:
                    out = self.forward(generated[:, -self.config.max_seq_len:])
                    logits = out["logits"][:, -1, :]

                step_logits = logits.float().clone()
                if repetition_penalty != 1.0:
                    for row in range(b):
                        unique_ids = torch.unique(generated[row])
                        vals = step_logits[row, unique_ids]
                        step_logits[row, unique_ids] = torch.where(
                            vals < 0, vals * repetition_penalty, vals / repetition_penalty
                        )

                if temperature <= 0.0:
                    next_token = torch.argmax(step_logits, dim=-1, keepdim=True)
                else:
                    step_logits = step_logits / temperature
                    if top_k > 0 and top_k < step_logits.shape[-1]:
                        kth = torch.topk(step_logits, top_k, dim=-1).values[:, -1:]
                        step_logits = step_logits.masked_fill(step_logits < kth, float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(step_logits, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cumprobs = torch.cumsum(probs, dim=-1)
                        mask = cumprobs > top_p
                        mask[:, 1:] = mask[:, :-1].clone()
                        mask[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
                        step_logits = torch.full_like(step_logits, float("-inf"))
                        step_logits.scatter_(1, sorted_idx, sorted_logits)
                    probs = F.softmax(step_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                generated = torch.cat([generated, next_token], dim=1)
                if on_token is not None and b == 1:
                    on_token(int(next_token.item()))
                if b == 1 and int(next_token.item()) in eos_set:
                    break

                if use_kv_cache and cur_pos < total_len - 1:
                    out = self.forward(next_token, kv_cache=cache, start_pos=cur_pos)
                    logits = out["logits"][:, -1, :]
                    cur_pos += 1
                elif use_kv_cache:
                    break
            return generated
        finally:
            if was_training:
                self.train()
