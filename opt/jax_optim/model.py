"""A small pre-norm transformer with scanned layers, for the benchmarks."""
import jax
import jax.numpy as jnp
import optax

from fast_optax import Params


def init(key, vocab, d, ff, heads, layers):
    def w(key, *shape):
        return 0.02 * jax.random.normal(key, shape)

    k = jax.random.split(key, 7)
    return Params(
        outer={"emb": w(k[0], vocab, d), "norm": jnp.ones(d)},
        layers={"qkv": w(k[1], layers, d, 3 * d), "out": w(k[2], layers, d, d),
                "gate": w(k[3], layers, d, ff), "up": w(k[4], layers, d, ff),
                "down": w(k[5], layers, ff, d),
                "n1": jnp.ones((layers, d)), "n2": jnp.ones((layers, d))})


def rms(x, scale):
    return x * scale * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)


def make_fns(heads):
    def embed(outer, batch):
        return outer["emb"][batch[:, :-1]]

    def layer(p, x):
        b, t, d = x.shape
        q, k, v = jnp.split((rms(x, p["n1"]) @ p["qkv"]).reshape(b, t, heads, -1), 3, -1)
        x = x + jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(b, t, d) @ p["out"]
        h = rms(x, p["n2"])
        return x + (jax.nn.silu(h @ p["gate"]) * (h @ p["up"])) @ p["down"]

    def loss(outer, x, batch):
        logits = rms(x, outer["norm"]) @ outer["emb"].T      # tied embedding
        return optax.softmax_cross_entropy_with_integer_labels(logits, batch[:, 1:]).mean()

    return embed, layer, loss
