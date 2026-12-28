"""Optional: retrain the tiny character model used in Lab 5 (a trained checkpoint is already in model/).

Uses JAX on CPU (pip install jax). ~115K parameters, trains in a few minutes on a laptop.
The math mirrors tinyllm.py exactly (same RMSNorm, rotate-half RoPE, SwiGLU, fused weights).

    python train_tiny_llm.py                 # downloads Tiny Shakespeare on first run
    python train_tiny_llm.py --steps 6000    # longer = better text
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = os.path.join(HERE, "model", "tinyshakespeare.txt")
OUT_PATH = os.path.join(HERE, "model", "tiny_llm.npz")


def get_text() -> str:
    if not os.path.exists(DATA_PATH):
        print("downloading", DATA_URL)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    with open(DATA_PATH) as f:
        return f.read()


def init_params(cfg, key):
    d, F, V = cfg["d_model"], cfg["ffn"], cfg["vocab_size"]
    std = 0.02
    proj_std = std / np.sqrt(2 * cfg["n_layers"])
    keys = iter(jax.random.split(key, 64))
    nrm = lambda shape, s=std: s * jax.random.normal(next(keys), shape, jnp.float32)  # noqa: E731
    p = {"tok_emb": nrm((V, d)), "final_norm": jnp.ones(d), "lm_head": nrm((V, d))}
    for i in range(cfg["n_layers"]):
        p[f"L{i}.attn_norm"] = jnp.ones(d)
        p[f"L{i}.wqkv"] = nrm((3 * d, d))
        p[f"L{i}.wo"] = nrm((d, d), proj_std)
        p[f"L{i}.ffn_norm"] = jnp.ones(d)
        p[f"L{i}.w_gate_up"] = nrm((2 * F, d))
        p[f"L{i}.w_down"] = nrm((d, F), proj_std)
    return p


def forward(p, tokens, cfg):
    """tokens: (B, T) int -> logits (B, T, V). Same math as TinyLLM.step, batched over time."""
    d, H = cfg["d_model"], cfg["n_heads"]
    hd = d // H
    eps = cfg["eps"]
    B, T = tokens.shape

    def rmsnorm(x, g):
        return x / jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + eps) * g

    inv_freq = cfg["rope_theta"] ** (-jnp.arange(0, hd, 2, dtype=jnp.float32) / hd)
    ang = jnp.arange(T, dtype=jnp.float32)[:, None] * inv_freq[None, :]          # (T, hd/2)
    cos = jnp.concatenate([jnp.cos(ang), jnp.cos(ang)], -1)[None, :, None, :]    # (1, T, 1, hd)
    sin = jnp.concatenate([jnp.sin(ang), jnp.sin(ang)], -1)[None, :, None, :]

    def rope(x):  # (B, T, H, hd)
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return x * cos + jnp.concatenate([-x2, x1], -1) * sin

    mask = jnp.tril(jnp.ones((T, T), bool))
    x = p["tok_emb"][tokens]
    for i in range(cfg["n_layers"]):
        h = rmsnorm(x, p[f"L{i}.attn_norm"])
        q, k, v = jnp.split(h @ p[f"L{i}.wqkv"].T, 3, -1)
        q, k = rope(q.reshape(B, T, H, hd)), rope(k.reshape(B, T, H, hd))
        v = v.reshape(B, T, H, hd)
        s = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(hd)
        s = jnp.where(mask, s, -1e30)
        a = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), v).reshape(B, T, d)
        x = x + a @ p[f"L{i}.wo"].T
        h = rmsnorm(x, p[f"L{i}.ffn_norm"])
        g, u = jnp.split(h @ p[f"L{i}.w_gate_up"].T, 2, -1)
        x = x + (jax.nn.silu(g) * u) @ p[f"L{i}.w_down"].T
    return rmsnorm(x, p["final_norm"]) @ p["lm_head"].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    text = get_text()
    vocab = "".join(sorted(set(text)))
    stoi = {c: i for i, c in enumerate(vocab)}
    data = np.array([stoi[c] for c in text], dtype=np.int32)
    split = int(0.95 * len(data))
    train, val = data[:split], data[split:]

    cfg = dict(vocab_size=len(vocab), d_model=64, n_layers=2, n_heads=4, ffn=192, ctx=128,
               rope_theta=10000.0, eps=1e-5)
    T = cfg["ctx"]
    params = init_params(cfg, jax.random.PRNGKey(args.seed))
    print("params:", sum(int(np.prod(v.shape)) for v in params.values()))

    def loss_fn(p, xb, yb):
        logits = forward(p, xb, cfg)
        logp = jax.nn.log_softmax(logits, -1)
        return -jnp.mean(jnp.take_along_axis(logp, yb[..., None], -1))

    # Plain Adam with linear warmup + cosine decay (no optax dependency).
    b1, b2, adam_eps, wd = 0.9, 0.99, 1e-8, 0.01

    @jax.jit
    def train_step(p, m, v, step, xb, yb):
        loss, g = jax.value_and_grad(loss_fn)(p, xb, yb)
        warm = jnp.minimum(1.0, (step + 1) / 200)
        cos = 0.5 * (1 + jnp.cos(jnp.pi * step / args.steps))
        lr = args.lr * warm * (0.1 + 0.9 * cos)
        m = jax.tree.map(lambda m_, g_: b1 * m_ + (1 - b1) * g_, m, g)
        v = jax.tree.map(lambda v_, g_: b2 * v_ + (1 - b2) * g_ * g_, v, g)
        t = step + 1
        def upd(p_, m_, v_):
            mh, vh = m_ / (1 - b1 ** t), v_ / (1 - b2 ** t)
            decay = wd * p_ if p_.ndim == 2 else 0.0
            return p_ - lr * (mh / (jnp.sqrt(vh) + adam_eps) + decay)
        return jax.tree.map(upd, p, m, v), m, v, loss

    eval_loss = jax.jit(loss_fn)
    rng = np.random.default_rng(args.seed)

    def batch(src):
        ix = rng.integers(0, len(src) - T - 1, args.batch)
        return (jnp.asarray(np.stack([src[i:i + T] for i in ix])),
                jnp.asarray(np.stack([src[i + 1:i + T + 1] for i in ix])))

    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    t0 = time.time()
    for step in range(args.steps):
        xb, yb = batch(train)
        params, m, v, loss = train_step(params, m, v, step, xb, yb)
        if step % 500 == 0 or step == args.steps - 1:
            vl = float(eval_loss(params, *batch(val)))
            print(f"step {step:5d}  train {float(loss):.3f}  val {vl:.3f}  ({time.time() - t0:.0f}s)")

    out = {k: np.asarray(v_, dtype=np.float32) for k, v_ in params.items()}
    np.savez(OUT_PATH, config=json.dumps(cfg), vocab=vocab, **out)
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
