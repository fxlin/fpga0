"""A tiny Llama-style character model, written in plain numpy for single-token decode.

Architecture (same shape as Llama, just very small):
    token embedding -> N x [RMSNorm -> fused QKV -> RoPE -> causal attention (KV cache) -> O proj -> residual
                            RMSNorm -> fused gate/up -> SiLU(gate) * up -> down proj -> residual]
                    -> final RMSNorm -> lm_head -> logits

Every matrix-vector product goes through a pluggable `Linear` backend so that the *same* decode loop can run
    * in float32                          (FloatBackend)        -- the reference
    * as bit-exact W4A8 integers in numpy (GoldenW4A8Backend)   -- what the hardware must reproduce
    * on the RTL engine in simulation      (see test_tinyllm.py) -- the "FPGA coprocessor"
Weights are stored (out_features, in_features), so y = W @ x, i.e. one output per matrix row,
which is exactly the order the hardware streams them in.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from common.quant import (dequant_output, gemv_w4a8_golden, quantize_act_int8,  # noqa: E402
                          quantize_w4_grouped)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "model", "tiny_llm.npz")

# The linear layers that run on the accelerator, in execution order for one layer.
LAYER_LINEARS = ("wqkv", "wo", "w_gate_up", "w_down")


@dataclass
class Config:
    vocab_size: int
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    ffn: int = 192
    ctx: int = 128
    rope_theta: float = 10000.0
    eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def load(path: str = DEFAULT_WEIGHTS):
    z = np.load(path)
    cfg = Config(**json.loads(str(z["config"])))
    vocab = str(z["vocab"])
    params = {k: z[k].astype(np.float32) for k in z.files if k not in ("config", "vocab")}
    return cfg, vocab, params


def linear_names(cfg: Config) -> list[str]:
    names = [f"L{i}.{n}" for i in range(cfg.n_layers) for n in LAYER_LINEARS]
    return names + ["lm_head"]


# ----------------------------------------------------------------------------- math helpers
def rmsnorm(x, g, eps):
    return (x / np.sqrt(np.mean(x * x) + eps) * g).astype(np.float32)


def silu(x):
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def rope(x, pos, cfg: Config):
    """Rotate-half RoPE on a (n_heads, head_dim) array at absolute position `pos`."""
    hd = cfg.head_dim
    inv_freq = cfg.rope_theta ** (-np.arange(0, hd, 2, dtype=np.float32) / hd)
    ang = pos * inv_freq
    cos = np.concatenate([np.cos(ang), np.cos(ang)]).astype(np.float32)
    sin = np.concatenate([np.sin(ang), np.sin(ang)]).astype(np.float32)
    x1, x2 = x[:, : hd // 2], x[:, hd // 2:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return (x * cos + rot * sin).astype(np.float32)


# ----------------------------------------------------------------------------- backends
class FloatBackend:
    """Plain float32 y = W @ x."""

    def __init__(self, params):
        self.params = params

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        return (self.params[name] @ x).astype(np.float32)


class QuantizedModel:
    """Holds the W4A8-quantized version of every linear layer."""

    def __init__(self, params, cfg: Config, G: int = 32):
        self.G = G
        self.layers = {}
        for name in linear_names(cfg):
            q, m, S = quantize_w4_grouped(params[name], G)
            self.layers[name] = (q, m, S)


class GoldenW4A8Backend:
    """Bit-exact integer model of the accelerator. Also records every call for comparison."""

    def __init__(self, qmodel: QuantizedModel):
        self.qm = qmodel
        self.trace = []                      # list of (name, xq, y_int)

    def __call__(self, name: str, x: np.ndarray) -> np.ndarray:
        q, m, S = self.qm.layers[name]
        xq, sx = quantize_act_int8(x)
        y_int = gemv_w4a8_golden(q, m, xq, self.qm.G)
        self.trace.append((name, xq, y_int))
        return dequant_output(y_int, S, sx)


# ----------------------------------------------------------------------------- the model
class TinyLLM:
    def __init__(self, cfg: Config, params, linear):
        self.cfg, self.p, self.linear = cfg, params, linear
        self.reset()

    def reset(self):
        c = self.cfg
        self.k_cache = np.zeros((c.n_layers, c.ctx, c.n_heads, c.head_dim), np.float32)
        self.v_cache = np.zeros_like(self.k_cache)
        self.pos = 0

    def step(self, token: int) -> np.ndarray:
        """Decode one token: consume `token` at position self.pos, return next-token logits."""
        c, p = self.cfg, self.p
        assert self.pos < c.ctx, "context full"
        x = p["tok_emb"][token].copy()
        for i in range(c.n_layers):
            # ---- attention block
            h = rmsnorm(x, p[f"L{i}.attn_norm"], c.eps)
            qkv = self.linear(f"L{i}.wqkv", h)                       # accelerator
            q, k, v = np.split(qkv, 3)
            q = rope(q.reshape(c.n_heads, c.head_dim), self.pos, c)
            k = rope(k.reshape(c.n_heads, c.head_dim), self.pos, c)
            self.k_cache[i, self.pos] = k
            self.v_cache[i, self.pos] = v.reshape(c.n_heads, c.head_dim)
            K = self.k_cache[i, : self.pos + 1]                      # (t, H, hd)
            V = self.v_cache[i, : self.pos + 1]
            scores = np.einsum("hd,thd->ht", q, K) / np.sqrt(c.head_dim)
            scores -= scores.max(-1, keepdims=True)
            w = np.exp(scores)
            w /= w.sum(-1, keepdims=True)
            att = np.einsum("ht,thd->hd", w, V).reshape(-1).astype(np.float32)
            x = x + self.linear(f"L{i}.wo", att)                     # accelerator
            # ---- MLP block (SwiGLU)
            h = rmsnorm(x, p[f"L{i}.ffn_norm"], c.eps)
            gu = self.linear(f"L{i}.w_gate_up", h)                   # accelerator
            g, u = np.split(gu, 2)
            x = x + self.linear(f"L{i}.w_down", silu(g) * u)         # accelerator
        h = rmsnorm(x, p["final_norm"], c.eps)
        self.pos += 1
        return self.linear("lm_head", h)                             # accelerator


def generate(model: TinyLLM, vocab: str, prompt: str, n_new: int) -> str:
    """Greedy decoding. Prefill is done token-by-token (it's a decode-only engine)."""
    stoi = {ch: i for i, ch in enumerate(vocab)}
    model.reset()
    logits = None
    for ch in prompt:
        logits = model.step(stoi[ch])
    out = []
    for _ in range(n_new):
        nxt = int(np.argmax(logits))
        out.append(vocab[nxt])
        logits = model.step(nxt)
    return prompt + "".join(out)


def bits_per_char(model: TinyLLM, vocab: str, text: str) -> float:
    """Teacher-forced cross-entropy in bits/char, over windows of cfg.ctx characters."""
    stoi = {ch: i for i, ch in enumerate(vocab)}
    ids = [stoi[c] for c in text]
    ctx, nll, n = model.cfg.ctx, 0.0, 0
    for start in range(0, len(ids) - 1, ctx):
        model.reset()
        for t in range(start, min(start + ctx, len(ids) - 1)):
            logits = model.step(ids[t]).astype(np.float64)
            logits -= logits.max()
            nll -= logits[ids[t + 1]] - np.log(np.exp(logits).sum())
            n += 1
    return nll / n / np.log(2)


if __name__ == "__main__":
    cfg, vocab, params = load()
    prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:\n"
    qm = QuantizedModel(params, cfg)
    f_model = TinyLLM(cfg, params, FloatBackend(params))
    q_model = TinyLLM(cfg, params, GoldenW4A8Backend(qm))
    print("float32 :", repr(generate(f_model, vocab, prompt, 80)))
    print("W4A8    :", repr(generate(q_model, vocab, prompt, 80)))
    # quality check on held-out text (the last 5% of Tiny Shakespeare, not used for training)
    data_path = os.path.join(HERE, "model", "tinyshakespeare.txt")
    if os.path.exists(data_path):
        with open(data_path) as f:
            text = f.read()
        val = text[int(0.95 * len(text)):][:2048]
        print(f"held-out bits/char  float32: {bits_per_char(f_model, vocab, val):.3f}   "
              f"W4A8: {bits_per_char(q_model, vocab, val):.3f}")
