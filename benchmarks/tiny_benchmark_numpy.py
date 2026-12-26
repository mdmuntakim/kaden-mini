"""Pure-NumPy Transformer training & ablation benchmark (~100K params).

Trains a real decoder-only Transformer from scratch on the local codebase (byte-level)
with full analytical backpropagation, comparing:
  1. Baseline ("average" tiny GPT-style): standard init, learned positional + causal self-attn,
     ReLU FFN, LayerNorm, constant LR + naive AdamW (weight decay on all params).
  2. Upgraded (Code Intelligence v2 tiny): RoPE, RMSNorm, QK-Norm, SwiGLU, residual init scaling,
     proper weight-decay decoupling (0 decay on norms/1D params), WSD LR schedule, Z-loss.

Runs on CPU with zero dependencies beyond NumPy.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
import numpy as np


def load_corpus(root: Path) -> bytes:
    chunks = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        chunks.append(p.read_text(encoding="utf-8", errors="ignore"))
    text = "\n\n".join(chunks)
    return text.encode("utf-8")


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return x * s


def silu_grad(x: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return s * (1.0 + x * (1.0 - s))


def rmsnorm_fwd(x: np.ndarray, g: np.ndarray, eps: float = 1e-5):
    var = np.mean(x * x, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    x_hat = x * inv
    return x_hat * g, (x, x_hat, inv, g)


def rmsnorm_bwd(dout: np.ndarray, cache):
    x, x_hat, inv, g = cache
    dg = np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dx_hat = dout * g
    mean_term = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
    dx = inv * (dx_hat - x_hat * mean_term)
    return dx, dg


def layernorm_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    xc = x - mu
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    x_hat = xc * inv
    return x_hat * g + b, (x_hat, inv, g)


def layernorm_bwd(dout: np.ndarray, cache):
    x_hat, inv, g = cache
    axes = tuple(range(dout.ndim - 1))
    dg = np.sum(dout * x_hat, axis=axes)
    db = np.sum(dout, axis=axes)
    dx_hat = dout * g
    dx = inv * (dx_hat - np.mean(dx_hat, axis=-1, keepdims=True) - x_hat * np.mean(dx_hat * x_hat, axis=-1, keepdims=True))
    return dx, dg, db


def build_rope(seq_len: int, head_dim: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, inverse: bool = False):
    # x: [B, H, T, D], cos/sin: [T, D/2]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[None, None, :, :]
    s = -sin[None, None, :, :] if inverse else sin[None, None, :, :]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class TinyTransformerNP:
    def __init__(
        self,
        vocab_size: int = 256,
        num_layers: int = 3,
        hidden_size: int = 48,
        num_heads: int = 4,
        intermediate_size: int = 128,
        max_seq_len: int = 64,
        variant: str = "upgraded",
        seed: int = 42,
    ):
        self.vocab_size = vocab_size
        self.L = num_layers
        self.H = hidden_size
        self.nH = num_heads
        self.D = hidden_size // num_heads
        self.I = intermediate_size
        self.max_T = max_seq_len
        self.variant = variant
        rng = np.random.default_rng(seed)

        self.params: dict[str, np.ndarray] = {}
        std = 0.02
        self.params["tok_emb"] = rng.normal(0, std, (vocab_size, hidden_size)).astype(np.float32)

        if variant == "baseline":
            self.params["pos_emb"] = rng.normal(0, std, (max_seq_len, hidden_size)).astype(np.float32)
            self.params["fn_g"] = np.ones(hidden_size, dtype=np.float32)
            self.params["fn_b"] = np.zeros(hidden_size, dtype=np.float32)
            self.params["lm_head"] = rng.normal(0, std, (hidden_size, vocab_size)).astype(np.float32)
        else:
            # Tied embeddings + RMSNorm + RoPE + QK-Norm + SwiGLU + residual init scaling
            self.params["fn_g"] = np.ones(hidden_size, dtype=np.float32)
            self.cos, self.sin = build_rope(max_seq_len, self.D)

        r_std = std / math.sqrt(2 * num_layers) if variant != "baseline" else std
        for i in range(num_layers):
            p = f"l{i}."
            self.params[p + "an_g"] = np.ones(hidden_size, dtype=np.float32)
            self.params[p + "fn_g"] = np.ones(hidden_size, dtype=np.float32)
            if variant == "baseline":
                self.params[p + "an_b"] = np.zeros(hidden_size, dtype=np.float32)
                self.params[p + "fn_b"] = np.zeros(hidden_size, dtype=np.float32)
                self.params[p + "wq"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wk"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wv"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wo"] = rng.normal(0, r_std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "w1"] = rng.normal(0, std, (hidden_size, intermediate_size)).astype(np.float32)
                self.params[p + "w2"] = rng.normal(0, r_std, (intermediate_size, hidden_size)).astype(np.float32)
            else:
                self.params[p + "qn_g"] = np.ones(self.D, dtype=np.float32)
                self.params[p + "kn_g"] = np.ones(self.D, dtype=np.float32)
                self.params[p + "wq"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wk"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wv"] = rng.normal(0, std, (hidden_size, hidden_size)).astype(np.float32)
                self.params[p + "wo"] = rng.normal(0, r_std, (hidden_size, hidden_size)).astype(np.float32)
                # SwiGLU sized to match total parameter budget closely
                self.params[p + "wg"] = rng.normal(0, std, (hidden_size, intermediate_size)).astype(np.float32)
                self.params[p + "wu"] = rng.normal(0, std, (hidden_size, intermediate_size)).astype(np.float32)
                self.params[p + "wd"] = rng.normal(0, r_std, (intermediate_size, hidden_size)).astype(np.float32)

    def count_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward_backward(self, x_ids: np.ndarray, y_ids: np.ndarray, z_loss_w: float = 0.0, compute_grads: bool = True, loss_mask: np.ndarray | None = None):
        B, T = x_ids.shape
        grads = {k: np.zeros_like(v) for k, v in self.params.items()} if compute_grads else {}
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scale = 1.0 / math.sqrt(self.D)

        h = self.params["tok_emb"][x_ids]
        if self.variant == "baseline":
            h = h + self.params["pos_emb"][:T][None, :, :]

        caches = []
        for i in range(self.L):
            p = f"l{i}."
            h_in = h
            if self.variant == "baseline":
                hn, an_c = layernorm_fwd(h, self.params[p + "an_g"], self.params[p + "an_b"])
            else:
                hn, an_c = rmsnorm_fwd(h, self.params[p + "an_g"])

            q = (hn @ self.params[p + "wq"]).reshape(B, T, self.nH, self.D).transpose(0, 2, 1, 3)
            k = (hn @ self.params[p + "wk"]).reshape(B, T, self.nH, self.D).transpose(0, 2, 1, 3)
            v = (hn @ self.params[p + "wv"]).reshape(B, T, self.nH, self.D).transpose(0, 2, 1, 3)

            qn_c = kn_c = None
            if self.variant != "baseline":
                q, qn_c = rmsnorm_fwd(q, self.params[p + "qn_g"])
                k, kn_c = rmsnorm_fwd(k, self.params[p + "kn_g"])
                q = apply_rope(q, self.cos[:T], self.sin[:T])
                k = apply_rope(k, self.cos[:T], self.sin[:T])

            scores = (q @ k.transpose(0, 1, 3, 2)) * scale
            scores = np.where(mask[None, None, :, :], -1e9, scores)
            attn = softmax(scores, axis=-1)
            ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, self.H)
            ao = ctx @ self.params[p + "wo"]
            h_mid = h_in + ao

            if self.variant == "baseline":
                hn2, fn_c = layernorm_fwd(h_mid, self.params[p + "fn_g"], self.params[p + "fn_b"])
                z1 = hn2 @ self.params[p + "w1"]
                a1 = np.maximum(0.0, z1)
                ff = a1 @ self.params[p + "w2"]
                ff_c = (hn2, z1, a1)
            else:
                hn2, fn_c = rmsnorm_fwd(h_mid, self.params[p + "fn_g"])
                g_pre = hn2 @ self.params[p + "wg"]
                u_pre = hn2 @ self.params[p + "wu"]
                g_act = silu(g_pre)
                prod = g_act * u_pre
                ff = prod @ self.params[p + "wd"]
                ff_c = (hn2, g_pre, u_pre, g_act, prod)

            h = h_mid + ff
            caches.append((an_c, hn, q, k, v, qn_c, kn_c, attn, ctx, fn_c, ff_c))

        if self.variant == "baseline":
            h_fin, fnorm_c = layernorm_fwd(h, self.params["fn_g"], self.params["fn_b"])
            logits = h_fin @ self.params["lm_head"]
        else:
            h_fin, fnorm_c = rmsnorm_fwd(h, self.params["fn_g"])
            logits = h_fin @ self.params["tok_emb"].T

        # Stable cross-entropy + optional Z-loss
        m = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - m
        exp_l = np.exp(shifted)
        sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
        log_sum_exp = m + np.log(sum_exp)
        probs = exp_l / sum_exp

        N = B * T
        nll = -np.take_along_axis(logits - log_sum_exp, y_ids[:, :, None], axis=-1)[..., 0]
        if loss_mask is not None:
            denom = max(1.0, float(np.sum(loss_mask)))
            ce = float(np.sum(nll * loss_mask) / denom)
        else:
            denom = float(N)
            ce = float(np.mean(nll))
        z_loss = 0.0
        if z_loss_w > 0.0:
            lse_flat = log_sum_exp[..., 0]
            if loss_mask is not None:
                z_loss = z_loss_w * float(np.sum((lse_flat * lse_flat) * loss_mask) / denom)
            else:
                z_loss = z_loss_w * float(np.mean(lse_flat * lse_flat))
        loss = ce + z_loss

        if not compute_grads:
            return loss, ce, None

        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(T)[None, :], y_ids] -= 1.0
        if loss_mask is not None:
            dlogits *= loss_mask[:, :, None]
        dlogits /= denom
        if z_loss_w > 0.0:
            lse_flat = log_sum_exp
            z_grad = (2.0 * z_loss_w / denom) * lse_flat * probs
            if loss_mask is not None:
                z_grad *= loss_mask[:, :, None]
            dlogits += z_grad

        if self.variant == "baseline":
            grads["lm_head"] += h_fin.reshape(N, self.H).T @ dlogits.reshape(N, self.vocab_size)
            dh_fin = dlogits @ self.params["lm_head"].T
            dh, grads["fn_g"], grads["fn_b"] = layernorm_bwd(dh_fin, fnorm_c)
        else:
            grads["tok_emb"] += dlogits.reshape(N, self.vocab_size).T @ h_fin.reshape(N, self.H)
            dh_fin = dlogits @ self.params["tok_emb"]
            dh, grads["fn_g"] = rmsnorm_bwd(dh_fin, fnorm_c)

        for i in range(self.L - 1, -1, -1):
            p = f"l{i}."
            an_c, hn, q, k, v, qn_c, kn_c, attn, ctx, fn_c, ff_c = caches[i]

            if self.variant == "baseline":
                hn2, z1, a1 = ff_c
                grads[p + "w2"] += a1.reshape(N, self.I).T @ dh.reshape(N, self.H)
                da1 = dh @ self.params[p + "w2"].T
                dz1 = da1 * (z1 > 0)
                grads[p + "w1"] += hn2.reshape(N, self.H).T @ dz1.reshape(N, self.I)
                dhn2 = dz1 @ self.params[p + "w1"].T
                dh_mid_from_ff, grads[p + "fn_g"], grads[p + "fn_b"] = layernorm_bwd(dhn2, fn_c)
            else:
                hn2, g_pre, u_pre, g_act, prod = ff_c
                grads[p + "wd"] += prod.reshape(N, self.I).T @ dh.reshape(N, self.H)
                dprod = dh @ self.params[p + "wd"].T
                dg_act = dprod * u_pre
                du_pre = dprod * g_act
                dg_pre = dg_act * silu_grad(g_pre)
                grads[p + "wg"] += hn2.reshape(N, self.H).T @ dg_pre.reshape(N, self.I)
                grads[p + "wu"] += hn2.reshape(N, self.H).T @ du_pre.reshape(N, self.I)
                dhn2 = dg_pre @ self.params[p + "wg"].T + du_pre @ self.params[p + "wu"].T
                dh_mid_from_ff, grads[p + "fn_g"] = rmsnorm_bwd(dhn2, fn_c)

            dh_mid = dh + dh_mid_from_ff
            grads[p + "wo"] += ctx.reshape(N, self.H).T @ dh_mid.reshape(N, self.H)
            dctx = (dh_mid @ self.params[p + "wo"].T).reshape(B, T, self.nH, self.D).transpose(0, 2, 1, 3)

            dattn = dctx @ v.transpose(0, 1, 3, 2)
            dv = attn.transpose(0, 1, 3, 2) @ dctx
            dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
            dscores = np.where(mask[None, None, :, :], 0.0, dscores) * scale

            dq = dscores @ k
            dk = dscores.transpose(0, 1, 3, 2) @ q

            if self.variant != "baseline":
                dq = apply_rope(dq, self.cos[:T], self.sin[:T], inverse=True)
                dk = apply_rope(dk, self.cos[:T], self.sin[:T], inverse=True)
                dq, grads[p + "qn_g"] = rmsnorm_bwd(dq, qn_c)
                dk, grads[p + "kn_g"] = rmsnorm_bwd(dk, kn_c)

            dq_f = dq.transpose(0, 2, 1, 3).reshape(N, self.H)
            dk_f = dk.transpose(0, 2, 1, 3).reshape(N, self.H)
            dv_f = dv.transpose(0, 2, 1, 3).reshape(N, self.H)
            hn_f = hn.reshape(N, self.H)

            grads[p + "wq"] += hn_f.T @ dq_f
            grads[p + "wk"] += hn_f.T @ dk_f
            grads[p + "wv"] += hn_f.T @ dv_f
            dhn = (dq_f @ self.params[p + "wq"].T + dk_f @ self.params[p + "wk"].T + dv_f @ self.params[p + "wv"].T).reshape(B, T, self.H)

            if self.variant == "baseline":
                dh_in_from_attn, grads[p + "an_g"], grads[p + "an_b"] = layernorm_bwd(dhn, an_c)
            else:
                dh_in_from_attn, grads[p + "an_g"] = rmsnorm_bwd(dhn, an_c)
            dh = dh_mid + dh_in_from_attn

        if self.variant == "baseline":
            grads["pos_emb"][:T] += np.sum(dh, axis=0)
        np.add.at(grads["tok_emb"], x_ids, dh)
        return loss, float(ce), grads


def get_batch(data: np.ndarray, rng: np.random.Generator, batch_size: int, seq_len: int):
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([data[s : s + seq_len] for s in starts])
    y = np.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    return x, y


def eval_loss(model: TinyTransformerNP, val_data: np.ndarray, seq_len: int, batch_size: int = 16, n_batches: int = 6):
    rng = np.random.default_rng(9999)
    total_ce = 0.0
    for _ in range(n_batches):
        x, y = get_batch(val_data, rng, batch_size, seq_len)
        _, ce, _ = model.forward_backward(x, y, z_loss_w=0.0, compute_grads=False)
        total_ce += ce
    avg_ce = total_ce / n_batches
    return avg_ce, math.exp(min(20.0, avg_ce)), avg_ce / math.log(2.0)


def train_variant(
    name: str,
    model: TinyTransformerNP,
    train_data: np.ndarray,
    val_data: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    peak_lr: float,
    weight_decay: float,
    decouple_wd: bool,
    schedule: str,
    z_loss_w: float,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}
    beta1, beta2, eps = 0.9, 0.95, 1e-8
    warmup = max(10, int(0.08 * steps))

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        if schedule == "wsd":
            if step <= warmup:
                lr = peak_lr * step / warmup
            elif step < int(0.75 * steps):
                lr = peak_lr
            else:
                prog = (step - int(0.75 * steps)) / max(1, steps - int(0.75 * steps))
                lr = peak_lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        else:
            lr = peak_lr

        x, y = get_batch(train_data, rng, batch_size, seq_len)
        _, ce, grads = model.forward_backward(x, y, z_loss_w=z_loss_w, compute_grads=True)

        # Global grad clip = 1.0
        sq = sum(float(np.sum(g * g)) for g in grads.values())
        gnorm = math.sqrt(sq)
        clip = 1.0 / max(1.0, gnorm)

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for k, param in model.params.items():
            g = grads[k] * clip
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / bc1
            v_hat = v[k] / bc2
            wd = weight_decay if (not decouple_wd or param.ndim >= 2) else 0.0
            param -= lr * (m_hat / (np.sqrt(v_hat) + eps) + wd * param)

        if step in {1, steps // 2, steps}:
            val_ce, val_ppl, val_bpb = eval_loss(model, val_data, seq_len)
            print(
                f"  [{name}] step={step:3d}/{steps} lr={lr:.5f} train_ce={ce:.4f} "
                f"val_ce={val_ce:.4f} ppl={val_ppl:.2f} bpb={val_bpb:.3f}"
            )
    elapsed = time.perf_counter() - t0
    val_ce, val_ppl, val_bpb = eval_loss(model, val_data, seq_len)
    tok_s = (steps * batch_size * seq_len) / max(1e-6, elapsed)
    return {
        "name": name,
        "params": model.count_params(),
        "val_ce": val_ce,
        "val_ppl": val_ppl,
        "val_bpb": val_bpb,
        "tok_s": tok_s,
        "elapsed": elapsed,
    }


def main():
    repo_root = Path(__file__).resolve().parent.parent
    raw = load_corpus(repo_root)
    data = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    split = int(len(data) * 0.85)
    train_data, val_data = data[:split], data[split:]
    print(f"Corpus: {len(data):,} bytes ({len(train_data):,} train / {len(val_data):,} val)")

    # ~100K param iso-budget comparison: Baseline vs Upgraded v2
    base_100k = TinyTransformerNP(
        vocab_size=256, num_layers=3, hidden_size=48, num_heads=4,
        intermediate_size=192, max_seq_len=64, variant="baseline", seed=42
    )
    upg_100k = TinyTransformerNP(
        vocab_size=256, num_layers=3, hidden_size=48, num_heads=4,
        intermediate_size=144, max_seq_len=64, variant="upgraded", seed=42
    )
    print(f"\n=== ~100K Iso-Parameter Benchmark (Baseline={base_100k.count_params():,} vs Upgraded={upg_100k.count_params():,}) ===")
    steps = 350
    r_base = train_variant(
        "baseline-100k", base_100k, train_data, val_data,
        steps=steps, batch_size=16, seq_len=48, peak_lr=2e-3,
        weight_decay=0.1, decouple_wd=False, schedule="constant", z_loss_w=0.0,
    )
    r_upg = train_variant(
        "upgraded-100k", upg_100k, train_data, val_data,
        steps=steps, batch_size=16, seq_len=48, peak_lr=4e-3,
        weight_decay=0.03, decouple_wd=True, schedule="wsd", z_loss_w=1e-4,
    )

    print("\n=== SUMMARY ===")
    for r in (r_base, r_upg):
        print(
            f"{r['name']:16s} | params={r['params']:7,d} | val_ce={r['val_ce']:.4f} | "
            f"ppl={r['val_ppl']:6.2f} | bpb={r['val_bpb']:.3f} | tok/s={r['tok_s']:,.0f} | time={r['elapsed']:.1f}s"
        )
    ppl_ratio = r_base["val_ppl"] / max(1e-9, r_upg["val_ppl"])
    loss_delta = r_base["val_ce"] - r_upg["val_ce"]
    print(f"\nMeasured gain: {ppl_ratio:.2f}x lower perplexity (Δval_ce = -{loss_delta:.4f} nats/byte)")


if __name__ == "__main__":
    main()
