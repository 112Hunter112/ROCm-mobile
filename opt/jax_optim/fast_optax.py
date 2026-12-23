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

import jax
import jax.numpy as jnp
import optax

Params = collections.namedtuple("Params", "outer layers")
State = collections.namedtuple("State", "outer layers")


def init_state(opt, params):
    """Optimizer state for make_fused_step: one independent state per layer."""
    return State(opt.init(params.outer), jax.vmap(opt.init)(params.layers))


def make_fused_step(embed_fn, layer_fn, loss_fn, opt):
    """Build step(params, state, batch) -> (params, state, loss).

    embed_fn(outer, batch) -> x
    layer_fn(layer, x) -> x           params.layers has a leading layer axis
    loss_fn(outer, x, batch) -> loss  scalar

    The result equals a normal step with `opt` as long as `opt` treats every
    tensor on its own (SGD, Adam, AdamW, schedules). Anything that looks across
    tensors sees one layer at a time here: optax.clip_by_global_norm becomes
    per-layer clipping. Each layer's forward runs twice, as with jax.checkpoint.

    Jit it with donate_argnums=(0, 1); without donation the memory is not saved.
    """
    def step(params, state, batch):
        outer, layers = params
        x, embed_vjp = jax.vjp(lambda o: embed_fn(o, batch), outer)
        x, inputs = jax.lax.scan(lambda h, p: (layer_fn(p, h), h), x, layers)
        loss, (g_outer, ct) = jax.value_and_grad(loss_fn, argnums=(0, 1))(outer, x, batch)

        def backward(carry, i):
            # Layers and state travel in the carry so XLA can write them in place.
            layers, states, ct = carry
            layer, s = jax.tree.map(
                lambda a: jax.lax.dynamic_index_in_dim(a, i, keepdims=False), (layers, states))
            _, vjp = jax.vjp(layer_fn, layer, inputs[i])
            g, ct = vjp(ct)
            updates, s = opt.update(g, s, layer)
            layer = optax.apply_updates(layer, updates)
            # Finish this layer's new values before writing any of them. Without the
            # barrier XLA fuses the update into the write, still needs the old
            # arrays afterwards, and copies every stacked array at every layer.
            layer, s = jax.lax.optimization_barrier((layer, s))
            layers, states = jax.tree.map(
                lambda a, b: jax.lax.dynamic_update_index_in_dim(a, b, i, 0), (layers, states), (layer, s))
            return (layers, states, ct), None

        n = jax.tree.leaves(layers)[0].shape[0]
        (layers, s_layers, ct), _ = jax.lax.scan(
            backward, (layers, state.layers, ct), jnp.arange(n), reverse=True)

        g_outer = jax.tree.map(jnp.add, g_outer, embed_vjp(ct)[0])
        updates, s_outer = opt.update(g_outer, state.outer, outer)
        return Params(optax.apply_updates(outer, updates), layers), State(s_outer, s_layers), loss

    return step


def make_plain_step(embed_fn, layer_fn, loss_fn, opt):
    """The usual step, for comparison: full gradient first, then Optax."""
    def loss_of(params, batch):
        body = jax.checkpoint(lambda h, p: (layer_fn(p, h), None))
        x, _ = jax.lax.scan(body, embed_fn(params.outer, batch), params.layers)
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
