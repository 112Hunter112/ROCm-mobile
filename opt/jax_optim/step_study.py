"""Isolated CPU measurements for the fixed 54.5M-parameter step. Run from here."""
import argparse
import json
import os
from pathlib import Path
import re
import resource
import time

import jax
import jaxlib
import jax.numpy as jnp
import numpy as np
import optax

from bench_optax import SIZES
from bench_speed import RTOL, ATOL
import fast_optax as fast
import model

DIMS = SIZES["small"]
DONATE = (0, 1)
LOG = Path("../../docs/results/experiments.jsonl")


def record(path, row):
    row.update(backend=jax.default_backend(), jax=jax.__version__, jaxlib=jaxlib.__version__,
               optax=optax.__version__, affinity=sorted(os.sched_getaffinity(0)),
               dims=DIMS, precision="fp32", batch=2, sequence=128, seeds=[0, 1])
    line = json.dumps(row, allow_nan=False)
    with path.open("a", encoding="utf8") as output:
        print(line, file=output)
    print(line, flush=True)


def initial():
    p = model.init(jax.random.key(0), *DIMS)
    batch = jax.random.randint(jax.random.key(1), (2, 129), 0, DIMS[0])
    return p, batch


def case(name):
    p, batch = initial()
    tx = optax.adamw(1e-4)
    embed, layer, loss = model.make_fns(DIMS[3])
    if name == "separate":
        p = fast.unstack(p)
    if name == "pack":
        tx = fast.flatten_small(tx)
    if name == "dots":
        layer = jax.checkpoint(layer, policy=jax.checkpoint_policies.dots_saveable)
    if name == "fused":
        step = fast.make_fused_step(embed, layer, loss, tx)
        state = fast.init_state(tx, p)
    else:
        step = fast.make_plain_step(embed, layer, loss, tx, scanned=name != "separate",
                                    remat=name in ("original", "remat"),
                                    unroll=1 if name in ("original", "scan") else True)
        state = tx.init(p)
    return step, jax.block_until_ready((p, state, batch))


def compile_step(fn, args, donation):
    t = time.perf_counter()
    exe = jax.jit(fn, donate_argnums=donation).lower(*args).compile()
    seconds = time.perf_counter() - t
    m = exe.memory_analysis()
    need = (m.argument_size_in_bytes + m.output_size_in_bytes +
            m.temp_size_in_bytes - m.alias_size_in_bytes)
    hlo = exe.as_text()
    ops = {op: len(re.findall(r" = [^\n]*? " + op + r"\(", hlo))
           for op in ("copy", "fusion", "dot", "while")}
    return exe, dict(compile_s=seconds, static_mib=need / 2**20, hlo=ops,
                     alias_mib=m.alias_size_in_bytes / 2**20)


def summary(samples):
    return dict(ms=samples, median=float(np.median(samples)),
                p95=float(np.percentile(samples, 95)))


def timed(fn, *args):
    start = time.perf_counter_ns()
    result = jax.block_until_ready(fn(*args))
    return result, (time.perf_counter_ns() - start) / 1e6


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def bench(name, steps):
    step, args = case(name)
    exe, info = compile_step(step, args, () if name == "no_donation" else DONATE)
    p, s, batch = args
    del args
    times = []
    for i in range(steps + 2):
        if i == 2:
            # Linux clear_refs mode 5 resets this process's RSS high water mark only.
            Path("/proc/self/clear_refs").write_text("5\n")
            info["start_mib"] = peak()
        (p, s, loss), elapsed = timed(exe, p, s, batch)
        if not np.isfinite(float(loss)):
            raise ValueError("nonfinite loss")
        if i >= 2:
            times.append(elapsed)
    return dict(kind="trial", name=name, warmup=2, rss_mib=peak(), loss=float(loss),
                **info, **summary(times))


def profile(steps):
    p, batch = initial()
    tx = optax.adamw(1e-4)
    state = tx.init(p)
    embed, layer, loss = model.make_fns(DIMS[3])

    def objective(params, tokens):
        def body(h, w):
            return layer(w, h), None
        x, _ = jax.lax.scan(body, embed(params.outer, tokens), params.layers, unroll=True)
        return loss(params.outer, x, tokens)

    def forward(params, tokens):
        return jax.vjp(lambda w: objective(w, tokens), params)

    def backward(pullback, seed):
        return pullback(seed)[0]

    def update(w, s, g):
        delta, s = tx.update(g, s, w)
        return optax.apply_updates(w, delta), s

    host = np.array(batch)
    fwd, bwd, opt = map(jax.jit, (forward, backward, update))
    samples = []
    for i in range(steps + 2):
        tokens, t = timed(jax.device_put, host)
        (value, pb), f = timed(fwd, p, tokens)
        g, b = timed(bwd, pb, jnp.ones_like(value))
        del pb
        (p, state), o = timed(opt, p, state, g)
        del g
        if i >= 2:
            samples.append([t, f, b, o])
    parts = {k: summary(list(v)) for k, v in zip(
        ["transfer", "forward", "backward", "optimizer"], zip(*samples))}
    total = sum(part["median"] for part in parts.values())
    for part in parts.values():
        part["ceiling"] = total / (total - part["median"])
    return dict(kind="profile", name="stock", parts=parts, loss=float(value))


NAMES = ["original", "stock", "scan", "remat", "separate", "dots", "pack",
         "no_donation", "fused"]


def canonical(name, params, state):
    """Compare all AdamW counts, mu and nu in the stacked reference layout."""
    if name == "fused":
        outer, layers = state.outer[0], state.layers[0]
        if not np.all(np.asarray(layers.count) == int(outer.count)):
            raise ValueError("divergent layer counts")
        return (params, outer.count, fast.Params(outer.mu, layers.mu),
                fast.Params(outer.nu, layers.nu))
    adam = state[0]
    if name == "separate":
        def stack(p):
            return fast.Params(p.outer, jax.tree.map(lambda *xs: np.stack(xs), *p.layers))
        return stack(params), adam.count, stack(adam.mu), stack(adam.nu)
    return params, adam.count, adam.mu, adam.nu


def compare(expected, observed):
    if jax.tree.structure(expected) != jax.tree.structure(observed):
        raise ValueError("structure mismatch")
    maximum = 0.
    for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(observed)):
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("shape/dtype mismatch")
        x, y = x.ravel(), y.ravel()
        for i in range(0, x.size, 2**20):
            a, b = x[i:i + 2**20], y[i:i + 2**20]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError("nonfinite state")
            if np.array_equal(a, b):
                continue
            maximum = max(maximum, float(np.max(np.abs(a - b))))
            if not np.allclose(b, a, rtol=RTOL, atol=ATOL):
                raise ValueError(f"out of tolerance, max absolute difference {maximum}")
    return maximum


def verify(names, log):
    # Independent trajectories. Compare every loss, and all parameters and
    # moments at fixed checkpoints, outside the timing and peak RSS runs.
    active = {}
    for name in ["stock", *names]:
        step, args = case(name)
        exe, _ = compile_step(step, args, () if name == "no_donation" else DONATE)
        active[name] = [exe, args, [], 0.]
    checks = [1, 3, 10, 25, 50, 75, 100]
    for i in range(1, 101):
        for name in list(active):
            exe, (p, s, tokens), curve, maximum = active[name]
            p, s, value = jax.block_until_ready(exe(p, s, tokens))
            active[name][1] = (p, s, tokens)
            curve.append(float(value))
            try:
                if not np.isclose(curve[-1], active["stock"][2][-1], rtol=RTOL, atol=ATOL):
                    raise ValueError("loss mismatch")
                if i in checks:
                    if name == "stock":
                        ref = jax.tree.map(np.asarray, canonical(name, p, s))
                    else:
                        active[name][3] = max(maximum, compare(ref, canonical(name, p, s)))
            except ValueError as error:
                if name == "stock":
                    raise
                record(log, dict(kind="verification", name=name, passed=False,
                                 step=i, reason=str(error), rtol=RTOL, atol=ATOL))
                del active[name]
        if i in checks:
            del ref
            print("checked", i, list(active), flush=True)
        if len(active) == 1:
            break
    for name, (_, _, curve, maximum) in active.items():
        if i == 100:
            record(log, dict(kind="verification", name=name, passed=True, step=i,
                             checks=checks, losses=curve, max_error=maximum,
                             rtol=RTOL, atol=ATOL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES + ["profile", "verify"])
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--compare", nargs="+", choices=[n for n in NAMES if n not in ("stock", "pack")])
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    if args.steps < 1 or jax.default_backend() != "cpu" or jax.config.jax_enable_x64:
        parser.error("requires CPU, x64 disabled and positive steps")
    if args.name == "verify":
        if not args.compare or len(set(args.compare)) != len(args.compare):
            parser.error("verify requires distinct --compare variants")
        verify(args.compare, args.log)
        return
    row = profile(args.steps) if args.name == "profile" else bench(args.name, args.steps)
    record(args.log, row)


if __name__ == "__main__":
    main()
