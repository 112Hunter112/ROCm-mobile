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
import json
import math
import platform
from pathlib import Path
import statistics as st
import sys
import time

import jax
import jax.numpy as jnp
import optax

import model
from fast_optax import flatten_small, init_state, make_fused_step, make_plain_step, unstack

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
    check_gpu()
    jax.block_until_ready(args)
    started = time.perf_counter()
    compiled = jax.jit(step, donate_argnums=tuple(range(carry)) if donate else ()).lower(*args).compile()
    compile_s = time.perf_counter() - started
    m = compiled.memory_analysis()
    memory = None
    if m is not None:
        memory = dict(arguments=m.argument_size_in_bytes, outputs=m.output_size_in_bytes,
                      temporaries=m.temp_size_in_bytes, aliases=m.alias_size_in_bytes)
        memory["estimated"] = (memory["arguments"] + memory["outputs"]
                               + memory["temporaries"] - memory["aliases"])
    hlo = compiled.as_text()
    fusions = hlo.count(" fusion(") if hlo is not None else None
    args = [jax.tree.map(jnp.copy, a) for a in args]     # donation consumes them
    times = []
    losses = []
    for i in range(trials + 2):
        check_gpu()
        t = time.perf_counter()
        out = jax.block_until_ready(compiled(*args))
        elapsed = time.perf_counter() - t
        if i >= 2:
            times.append(elapsed * 1000)
        if len(out) > carry:
            loss = float(out[carry])
            if not math.isfinite(loss):
                raise ValueError(f"{name}: non-finite training loss")
            losses.append(loss)
        args[:carry] = out[:carry]
    q = st.quantiles(times, n=4, method="inclusive")
    median, iqr = st.median(times), q[2] - q[0]
    mib = f"{memory['estimated'] / 2**20:.1f}" if memory else "n/a"
    print(f"{name:<24} {median:>10.2f} {iqr:>8.2f} {mib:>10} {str(fusions):>8}", flush=True)
    return dict(variant=name, donate=donate, compile_s=compile_s, memory_bytes=memory,
                hlo_fusions=fusions, median_ms=median, iqr_ms=iqr, samples_ms=times,
                losses_including_warmup=losses)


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
    clipped = optax.chain(optax.clip_by_global_norm(0.1), adamw)
    runs = []
    cases = [
        ("adamw", make_plain_step, adamw, False, {}),
        ("donated", make_plain_step, adamw, True, {}),
        ("flatten", make_plain_step, flat, True, {}),
        ("fused", make_fused_step, adamw, True, {}),
        ("fused_bf16", make_fused_step, half, True, {}),
    ]
    if a.extended:
        cases.extend([
            ("donated_unrolled", make_plain_step, adamw, True, {"scanned": False}),
            ("clip_reference", make_plain_step, clipped, True, {}),
            ("clip_two_pass", make_fused_step, adamw, True, {"max_grad_norm": 0.1}),
        ])
    for name, make, opt, donate, options in cases:
        tree = params if options.get("scanned", True) else unstack(params)
        state = init_state(opt, tree) if make is make_fused_step else opt.init(tree)
        runs.append(measure(name, make(*fns, opt, **options), (tree, state, batch), donate, a.trials, 2))
        del state, tree
    return n, runs


def leaves(a):
    """LoRA shapes for Qwen2.5-0.5B: 24 layers x 7 targets x (A, B), rank 8."""
    dims = [(896, 896), (896, 128), (896, 128), (896, 896), (896, 4864), (896, 4864), (4864, 896)]
    params = [(jnp.ones((i, 8)), jnp.ones((8, o))) for _ in range(24) for i, o in dims]
    grads = jax.tree.map(lambda x: x * 1e-3, params)
    print(f"{len(jax.tree.leaves(params))} tensors, {sum(x.size for x in jax.tree.leaves(params)) / 1e6:.1f}M parameters")
    header()
    runs = []
    for name, opt in [("adamw", optax.adamw(1e-4)),
                      ("optax.flatten", optax.flatten(optax.adamw(1e-4))),
                      ("flatten_small 16k", flatten_small(optax.adamw(1e-4), 16384))]:
        def step(p, s, g, opt=opt):
            u, s = opt.update(g, s, p)
            return optax.apply_updates(p, u), s
        runs.append(measure(name, step, (params, opt.init(params), grads), True, a.trials, 2))
    return sum(x.size for x in jax.tree.leaves(params)), runs


def benchmark(a):
    check_gpu()
    n, runs = {"train": train, "leaves": leaves}[a.exp](a)
    result = dict(experiment=a.exp, backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                  python=platform.python_version(), jax=jax.__version__, optax=optax.__version__,
                  trials=a.trials, warmup=2, parameters=n, variants=runs)
    if a.exp == "train":
        result.update(size=a.size, batch=a.batch, sequence=a.seq, dimensions=SIZES[a.size],
                      parameter_seed=0, input_seed=1)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["train", "leaves"])
    ap.add_argument("--size", choices=SIZES, default="tiny")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--extended", action="store_true", help="unrolled baseline and clipping comparison")
    ap.add_argument("--json", type=Path, help="new file for timings and compiler memory breakdown")
    a = ap.parse_args()
    if a.batch <= 0 or a.seq <= 0 or a.trials < 2:
        ap.error("positive batch, positive sequence length and at least two trials required")
    if a.extended and a.exp != "train":
        ap.error("--extended is only defined for train")
    if a.json and a.json.exists():
        ap.error("choose a new path for --json")
    result = benchmark(a)
    if a.json:
        with a.json.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
