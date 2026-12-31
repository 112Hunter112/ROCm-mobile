"""
fast_optax.py: two ways to make an Optax step cheaper on one memory-bound GPU.

make_fused_step   update each layer inside the backward pass, so the full
                  gradient tree is never stored. Same idea as backward-fusion
                  (Jiang et al. 2021) and LOMO (Lv et al. 2023), for JAX models
                  that scan over identical layers.
flatten_small     like optax.flatten, but packs only the small tensors, so big
                  ones are not copied.
"""
import collections
import math

import jax
import jax.numpy as jnp
import optax

Params = collections.namedtuple("Params", "outer layers")
State = collections.namedtuple("State", "outer layers")


def init_state(opt, params):
    """Optimizer state for make_fused_step: one independent state per layer."""
    return State(opt.init(params.outer), jax.vmap(opt.init)(params.layers))


def make_fused_step(embed_fn, layer_fn, loss_fn, opt, *, max_grad_norm=None):
    """Build step(params, state, batch) -> (params, state, loss).

    embed_fn(outer, batch) -> x
    layer_fn(layer, x) -> x           params.layers has a leading layer axis
    loss_fn(outer, x, batch) -> loss  scalar

    The result equals a normal step with `opt` as long as `opt` treats every
    tensor on its own (SGD, Adam, AdamW, schedules). Anything that looks across
    tensors sees one layer at a time here: optax.clip_by_global_norm becomes
    per-layer clipping. For global clipping, pass an unclipped optimizer and a
    positive max_grad_norm. This adds a read-only reverse scan to measure the
    norm before updating any layer. Layer computations must be deterministic.

    Jit it with donate_argnums=(0, 1); without donation the memory is not saved.
    """
    if max_grad_norm is not None and (max_grad_norm <= 0 or not math.isfinite(max_grad_norm)):
        raise ValueError("max_grad_norm must be positive and finite")

    def step(params, state, batch):
        outer, layers = params
        count = jax.tree.leaves(layers)[0].shape[0]
        if not count or any(p.shape[0] != count for p in jax.tree.leaves(layers)):
            raise ValueError("all layer parameters need the same nonempty leading axis")
        x, embed_vjp = jax.vjp(lambda o: embed_fn(o, batch), outer)
        x, inputs = jax.lax.scan(lambda h, p: (layer_fn(p, h), h), x, layers)
        loss, (g_outer, ct) = jax.value_and_grad(loss_fn, argnums=(0, 1))(outer, x, batch)

        def gradients(layer, i, cotangent):
            _, vjp = jax.vjp(layer_fn, layer, inputs[i])
            return vjp(cotangent)

        if max_grad_norm is not None:
            def measure(carry, i):
                downstream, squared = carry
                layer = jax.tree.map(lambda a: a[i], layers)
                g, upstream = gradients(layer, i, downstream)
                return (upstream, squared + optax.tree.norm(g, squared=True)), None

            norm_dtype = jnp.result_type(*jax.tree.leaves(layers), jnp.float32)
            (upstream, squared), _ = jax.lax.scan(
                measure, (ct, jnp.zeros((), norm_dtype)), jnp.arange(count), reverse=True)
            # The embedding is tied to the output projection. Sum the two
            # contributions before squaring, otherwise the cross term is lost.
            g_outer = jax.tree.map(jnp.add, g_outer, embed_vjp(upstream)[0])
            squared = squared + optax.tree.norm(g_outer, squared=True)
            keep = jnp.sqrt(squared) < max_grad_norm
            norm = jnp.sqrt(jnp.where(keep, 1.0, squared))

            def clip(tree):
                return jax.tree.map(
                    lambda x: jax.lax.select(keep, x, (x / norm.astype(x.dtype)) * max_grad_norm),
                    tree)
        else:
            def clip(tree):
                return tree

        def backward(carry, i):
            # Layers and state travel in the carry so XLA can write them in place.
            layers, states, ct = carry
            layer, s = jax.tree.map(
                lambda a: jax.lax.dynamic_index_in_dim(a, i, keepdims=False), (layers, states))
            g, ct = gradients(layer, i, ct)
            updates, s = opt.update(clip(g), s, layer)
            layer = optax.apply_updates(layer, updates)
            # Finish this layer's new values before writing any of them. Without the
            # barrier XLA fuses the update into the write, still needs the old
            # arrays afterwards, and copies every stacked array at every layer.
            layer, s = jax.lax.optimization_barrier((layer, s))
            layers, states = jax.tree.map(
                lambda a, b: jax.lax.dynamic_update_index_in_dim(a, b, i, 0), (layers, states), (layer, s))
            return (layers, states, ct), None

        (layers, s_layers, ct), _ = jax.lax.scan(
            backward, (layers, state.layers, ct), jnp.arange(count), reverse=True)

        if max_grad_norm is None:
            g_outer = jax.tree.map(jnp.add, g_outer, embed_vjp(ct)[0])
        updates, s_outer = opt.update(clip(g_outer), state.outer, outer)
        return Params(optax.apply_updates(outer, updates), layers), State(s_outer, s_layers), loss

    return step


def unstack(params):
    """Represent the layers as a tuple for a conventional unrolled baseline."""
    n = jax.tree.leaves(params.layers)[0].shape[0]
    return Params(params.outer, tuple(jax.tree.map(lambda a: a[i], params.layers) for i in range(n)))


def make_plain_step(embed_fn, layer_fn, loss_fn, opt, *, scanned=True, remat=True, unroll=1):
    """Compute the full gradient, then apply Optax.

    Scanned models can tune the scan's unroll factor. Set remat=False to
    retain activations for backward when memory allows. The default
    checkpoint and scan settings preserve the original memory trade-off.
    """
    def body(h, p):
        return layer_fn(p, h), None

    if remat:
        body = jax.checkpoint(body)

    def loss_of(params, batch):
        x = embed_fn(params.outer, batch)
        if scanned:
            x, _ = jax.lax.scan(body, x, params.layers, unroll=unroll)
        else:
            for layer in params.layers:
                x, _ = body(x, layer)
        return loss_fn(params.outer, x, batch)

    def step(params, state, batch):
        loss, g = jax.value_and_grad(loss_of)(params, batch)
        updates, state = opt.update(g, state, params)
        return optax.apply_updates(params, updates), state, loss

    return step


def flatten_small(inner, max_size=65536):
    """Run `inner` with all tensors of at most max_size elements packed into one
    vector per dtype. Larger tensors pass through untouched.

    Only for transforms that treat every element alike (SGD, Adam, AdamW).
    Weight-decay masks and factored optimizers need the original tree.
    """
    def pack(tree):
        small, large = collections.defaultdict(list), []
        for leaf in jax.tree.leaves(tree):
            if leaf.size <= max_size:
                small[str(leaf.dtype)].append(leaf.ravel())
            else:
                large.append(leaf)
        return {k: jnp.concatenate(v) for k, v in small.items()}, large

    def unpack(packed, like):
        small, large = packed
        large, at, out = iter(large), collections.Counter(), []
        leaves, treedef = jax.tree.flatten(like)
        for leaf in leaves:
            if leaf.size <= max_size:
                k = str(leaf.dtype)
                out.append(small[k][at[k]:at[k] + leaf.size].reshape(leaf.shape))
                at[k] += leaf.size
            else:
                out.append(next(large))
        return treedef.unflatten(out)

    def init(params):
        return inner.init(pack(params))

    def update(updates, state, params=None):
        new, state = inner.update(pack(updates), state, None if params is None else pack(params))
        return unpack(new, updates), state

    return optax.GradientTransformation(init, update)
