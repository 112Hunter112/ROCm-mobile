#!/usr/bin/env python3
"""Compare equivalent FP32 training steps and persistent optimizer layouts."""
import argparse
import json
import math
import os
from pathlib import Path
import random
from statistics import median, quantiles
import time

import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np
import optax

from bench_optax import SIZES, check_gpu
from fast_optax import make_plain_step
import model

RTOL = 5e-5
ATOL = 5e-6


def training(size, batch, sequence):
    vocab, hidden, wide, heads, count = SIZES[size]
    weights = model.init(jax.random.key(0), vocab, hidden, wide, heads, count)
    tokens = jax.random.randint(jax.random.key(1), (batch, sequence + 1), 0, vocab)
    fns = model.make_fns(heads)
    tx = optax.adamw(1e-4)
    # Compare one change at a time before combining saved activations and unrolling.
    recipes = (("scan_remat", True, 1), ("scan_saved", False, 1),
               ("four_remat", True, 4), ("four_saved", False, 4),
               ("fully_unrolled_remat", True, True), ("fully_unrolled_saved", False, True))
    cases = [
        (name, make_plain_step(*fns, tx, remat=remat, unroll=unroll),
         (weights, tx.init(weights), tokens), lambda result: result)
        for name, remat, unroll in recipes
    ]
    split_weights = dict(weights.layers)
    fused_weights = jnp.concatenate([split_weights.pop("gate"), split_weights.pop("up")], axis=-1)
    packed = weights._replace(layers=dict(split_weights, gate_up=fused_weights))

    def packed_layer(p, x):
        # Keep both projections in the parameter layout so each step issues
        # one wider matmul instead of concatenating weights at runtime.
        b, t, width = x.shape
        q, k, v = jnp.split((model.rms(x, p["n1"]) @ p["qkv"]).reshape(b, t, heads, -1), 3, -1)
        x = x + jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(b, t, width) @ p["out"]
        h = model.rms(x, p["n2"])
        gate, up = jnp.split(h @ p["gate_up"], 2, axis=-1)
        return x + (jax.nn.silu(gate) * up) @ p["down"]

    def original_layout(params):
        layers = dict(params.layers)
        layers["gate"], layers["up"] = jnp.split(layers.pop("gate_up"), 2, axis=-1)
        return params._replace(layers=layers)

    def normalize(result):
        p, (adam, *rest), value = result
        unpacked = adam._replace(mu=original_layout(adam.mu), nu=original_layout(adam.nu))
        return original_layout(p), (unpacked, *rest), value

    for name, unroll in (("packed_scan_saved", 1), ("packed_four_saved", 4),
                         ("packed_unrolled_remat", True)):
        step = make_plain_step(fns[0], packed_layer, fns[2], tx,
                               remat=name.endswith("_remat"), unroll=unroll)
        cases.append((name, step, (packed, tx.init(packed), tokens), normalize))
    return cases


def optimizer_only():
    dims = [(896, 896), (896, 128), (896, 128), (896, 896), (896, 4864), (896, 4864), (4864, 896)]
    shapes = [shape for _ in range(24) for i, o in dims for shape in ((i, 8), (8, o))]
    keys = jax.random.split(jax.random.key(0), 2 * len(shapes))
    weights = tuple(jax.random.normal(k, s) for k, s in zip(keys, shapes))
    grads = tuple(jax.random.normal(k, s) * 0.001
                  for k, s in zip(keys[len(shapes):], shapes))
    # The model keeps a flat layout between steps. Packing a new tree of
    # gradients inside each step is measured separately below.
    vector, unpack = ravel_pytree(weights)
    flat_grads, _ = ravel_pytree(grads)
    tx = optax.adamw(1e-4)
    tx_tree_flatten = optax.flatten(tx)

    def step(fn):
        def update(p, s, g):
            delta, s = fn.update(g, s, p)
            return optax.apply_updates(p, delta), s
        return update

    def unpack_result(result):
        p, (adam, *rest) = result
        state = (adam._replace(mu=unpack(adam.mu), nu=unpack(adam.nu)), *rest)
        return unpack(p), state

    def packed_transform_result(result):
        p, state = result
        return p, unpack_result((vector, state))[1]

    return [
        ("tree", step(tx), (weights, tx.init(weights), grads), lambda result: result),
        ("pack_each_step", step(tx_tree_flatten),
         (weights, tx_tree_flatten.init(weights), grads), packed_transform_result),
        ("persistent_vector", step(tx), (vector, tx.init(vector), flat_grads), unpack_result),
    ]


def prepare(cases, verify_steps):
    compiled = {}
    rejected = {}
    reference = None
    for name, step, args, normalize in cases:
        check_gpu()
        jax.block_until_ready(args)
        start = time.perf_counter()
        executable = jax.jit(step, donate_argnums=(0, 1)).lower(*args).compile()
        compile_s = time.perf_counter() - start
        m = executable.memory_analysis()
        if m is None:
            raise RuntimeError("the backend did not report compiled memory")
        peak = m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes - m.alias_size_in_bytes
        current = fresh(args)
        for _ in range(verify_steps):
            out = jax.block_until_ready(executable(*current))
            current = (*out[:2], args[2])
        result = jax.tree.map(np.asarray, normalize(out))
        if reference is None:
            reference = result
        if jax.tree.structure(result) != jax.tree.structure(reference):
            raise ValueError(f"{name} returned a different tree")
        max_error = 0.0
        mismatches = 0
        for expected, observed in zip(jax.tree.leaves(reference), jax.tree.leaves(result)):
            if observed.shape != expected.shape or observed.dtype != expected.dtype:
                raise ValueError(f"{name} returned a different shape or dtype")
            if not np.isfinite(observed).all():
                raise ValueError(f"{name} returned non-finite values")
            mismatches += int(np.count_nonzero(~np.isclose(observed, expected, rtol=RTOL, atol=ATOL)))
            max_error = max(max_error, float(np.max(np.abs(expected - observed), initial=0)))
        if mismatches:
            if not name.startswith("packed_"):
                raise ValueError(f"{name} differed from the control in {mismatches} values")
            rejected[name] = dict(mismatches=mismatches, max_error=max_error)
            print(f"{name} rejected: {mismatches} mismatches, max error {max_error:.3g}", flush=True)
            continue
        compiled[name] = dict(executable=executable, args=args, compile_s=compile_s,
                              estimated_bytes=peak, max_error=max_error, samples_ms=[])
        print(f"{name} verified after {verify_steps} steps", flush=True)
    return compiled, rejected


def fresh(args):
    # Preserve the initial params and state even when XLA donates the buffers.
    return (*jax.tree.map(jnp.copy, args[:2]), args[2])


def measure(compiled, rounds, steps):
    rng = random.Random(17)
    order = list(compiled)
    orders = []
    for _ in range(rounds):
        rng.shuffle(order)
        orders.append(list(order))
        for name in order:
            result = compiled[name]
            args = result["args"]
            current = fresh(args)
            executable = result["executable"]
            for i in range(steps + 2):
                check_gpu()
                start = time.perf_counter()
                out = jax.block_until_ready(executable(*current))
                elapsed = time.perf_counter() - start
                if len(out) == 3 and not math.isfinite(float(out[2])):
                    raise ValueError(f"{name} produced a non-finite loss")
                if i >= 2:
                    result["samples_ms"].append(elapsed * 1000)
                current = (*out[:2], args[2])
    return orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["train", "optimizer"])
    parser.add_argument("--size", choices=SIZES, default="small")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.sequence, args.rounds) < 1 or args.steps < 2:
        parser.error("use positive sizes and at least two timed steps")
    if args.output and args.output.exists():
        parser.error("choose a new output path")
    check_gpu()
    cases = (training(args.size, args.batch, args.sequence)
             if args.experiment == "train" else optimizer_only())
    compiled, rejected = prepare(cases, verify_steps=3)
    order = measure(compiled, args.rounds, args.steps)
    controls = next(iter(compiled.values()))
    control_ms = median(controls["samples_ms"])
    print(f"{'variant':25s} {'median ms':>10s} {'IQR ms':>10s} {'MiB':>9s} {'speedup':>9s}")
    report = dict(backend=jax.default_backend(), device=jax.devices()[0].device_kind,
                  jax=jax.__version__, optax=optax.__version__, rounds=order, warmup=2,
                  steps_per_round=args.steps, verified_steps=3, parameter_seed=0, batch_seed=1,
                  precision="fp32", rtol=RTOL, atol=ATOL, experiment=args.experiment,
                  variants={}, rejected=rejected)
    if hasattr(os, "sched_getaffinity"):
        report["logical_cpus"] = len(os.sched_getaffinity(0))
    if args.experiment == "train":
        report.update(size=args.size, batch=args.batch, sequence=args.sequence, dimensions=SIZES[args.size])
    for name, data in compiled.items():
        row = {key: v for key, v in data.items() if key not in {"executable", "args"}}
        times = row["samples_ms"]
        q = quantiles(times, n=4, method="inclusive")
        row.update(median_ms=median(times), iqr_ms=q[2] - q[0], speedup=control_ms / median(times))
        report["variants"][name] = row
        print(f"{name:25s} {row['median_ms']:10.2f} {row['iqr_ms']:10.2f} "
              f"{row['estimated_bytes'] / 2**20:9.1f} {row['speedup']:8.2f}x", flush=True)
    if args.output:
        with args.output.open("x", encoding="utf-8") as dst:
            json.dump(report, dst, indent=2, allow_nan=False)
            dst.write("\n")


if __name__ == "__main__":
    with jax.enable_x64(False):
        main()
