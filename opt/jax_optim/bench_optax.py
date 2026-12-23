#!/usr/bin/env python3
"""
bench_optax.py: what does each change to a JAX/Optax training step buy?

  python bench_optax.py train        whole training step, one change at a time
  python bench_optax.py leaves       optimizer step alone, on many small tensors
  python bench_optax.py train --size qwen --batch 4      Qwen2.5-0.5B layer shapes

Columns: median step time, memory the compiled step needs (arguments + outputs +
scratch, minus donated buffers), and HLO fusion instructions in the program.
On the RX 6800M, lock the clocks low first (see ../README.md).
"""
import argparse
from pathlib import Path
import statistics as st
import sys
import time

import jax
import jax.numpy as jnp
import optax

import model
from fast_optax import flatten_small, init_state, make_fused_step, make_plain_step

SIZES = {  # vocab, width, feed-forward, heads, layers
    "tiny": (512, 128, 512, 4, 4),
    "small": (8192, 512, 2048, 8, 12),
    "qwen": (32000, 896, 4864, 14, 24),
}
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rocm_guard


def check_gpu():
    if jax.default_backend() != "cpu":
        rocm_guard.check_gpu()


def measure(name, step, args, donate, trials, carry):
    """`carry` is how many leading arguments the step returns updated."""
    compiled = jax.jit(step, donate_argnums=tuple(range(carry)) if donate else ()).lower(*args).compile()
    m = compiled.memory_analysis()
    need = m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes - m.alias_size_in_bytes
    kernels = compiled.as_text().count(" fusion(")
    args = [jax.tree.map(jnp.copy, a) for a in args]     # donation consumes them
    times = []
    for i in range(trials + 2):
        check_gpu()
        t = time.perf_counter()
        out = jax.block_until_ready(compiled(*args))
        if i >= 2:
            times.append(time.perf_counter() - t)
        args[:carry] = out[:carry]
    q = st.quantiles(times, n=4)
    print(f"{name:<24} {st.median(times) * 1e3:>10.2f} {(q[2] - q[0]) * 1e3:>8.2f} {need / 2**20:>10.1f} {kernels:>8}", flush=True)


def header():
    print(f"device {jax.devices()[0].device_kind} | jax {jax.__version__} | optax {optax.__version__}")
    print(f"{'variant':<24} {'median ms':>10} {'IQR ms':>8} {'need MiB':>10} {'fusions':>8}")


def train(a):
    vocab, d, ff, heads, layers = SIZES[a.size]
    fns = model.make_fns(heads)
    params = model.init(jax.random.key(0), vocab, d, ff, heads, layers)
    batch = jax.random.randint(jax.random.key(1), (a.batch, a.seq + 1), 0, vocab)
    n = sum(x.size for x in jax.tree.leaves(params))
    print(f"{a.size}: {n / 1e6:.1f}M parameters ({n * 4 / 2**20:.0f} MiB), batch {a.batch}, seq {a.seq}")
    header()
    adamw = optax.adamw(1e-4)
    half = optax.adamw(1e-4, mu_dtype=jnp.bfloat16)      # changes rounding of momentum
    flat = optax.flatten(adamw)
    for name, make, opt, donate in [
            ("adamw", make_plain_step, adamw, False),
            ("+ donate", make_plain_step, adamw, True),
            ("+ optax.flatten", make_plain_step, flat, True),
            ("+ fused backward", make_fused_step, adamw, True),
            ("+ fused, bf16 momentum", make_fused_step, half, True)]:
        state = init_state(opt, params) if make is make_fused_step else opt.init(params)
        measure(name, make(*fns, opt), (params, state, batch), donate, a.trials, 2)
        del state


def leaves(a):
    """LoRA shapes for Qwen2.5-0.5B: 24 layers x 7 targets x (A, B), rank 8."""
    dims = [(896, 896), (896, 128), (896, 128), (896, 896), (896, 4864), (896, 4864), (4864, 896)]
    params = [(jnp.ones((i, 8)), jnp.ones((8, o))) for _ in range(24) for i, o in dims]
    grads = jax.tree.map(lambda x: x * 1e-3, params)
    print(f"{len(jax.tree.leaves(params))} tensors, {sum(x.size for x in jax.tree.leaves(params)) / 1e6:.1f}M parameters")
    header()
    for name, opt in [("adamw", optax.adamw(1e-4)),
                      ("optax.flatten", optax.flatten(optax.adamw(1e-4))),
                      ("flatten_small 16k", flatten_small(optax.adamw(1e-4), 16384))]:
        def step(p, s, g, opt=opt):
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        measure(name, step, (params, opt.init(params), grads), True, a.trials, 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["train", "leaves"])
    ap.add_argument("--size", choices=SIZES, default="tiny")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    if a.batch <= 0 or a.seq <= 0 or a.trials < 2:
        ap.error("positive batch, positive sequence length and at least two trials required")
    check_gpu()
    {"train": train, "leaves": leaves}[a.exp](a)
