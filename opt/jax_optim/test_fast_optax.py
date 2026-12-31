import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import model
from fast_optax import flatten_small, init_state, make_fused_step, make_plain_step, unstack

VOCAB, HEADS = 64, 4


@pytest.fixture(autouse=True)
def x64():
    """Double precision, so a real difference can't hide behind rounding."""
    with jax.enable_x64(True):
        yield


def setup():
    params = model.init(jax.random.key(0), VOCAB, 32, 48, HEADS, 3)
    batches = jax.random.randint(jax.random.key(1), (5, 2, 9), 0, VOCAB)
    return params, batches


def train(step, params, state, batches):
    step, losses = jax.jit(step), []
    for b in batches:
        params, state, loss = step(params, state, b)
        losses.append(float(loss))
    return params, losses


def close(a, b, tol=1e-9):
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=tol, rtol=tol), a, b)


@pytest.mark.parametrize("opt", [
    optax.sgd(0.1, momentum=0.9),
    optax.adamw(optax.warmup_cosine_decay_schedule(0, 1e-2, 2, 5), weight_decay=0.1),
], ids=["sgd", "adamw-schedule"])
def test_fused_step_matches_plain(opt):
    params, batches = setup()
    fns = model.make_fns(HEADS)
    want, l1 = train(make_plain_step(*fns, opt), params, opt.init(params), batches)
    got, l2 = train(make_fused_step(*fns, opt), params, init_state(opt, params), batches)
    close(got, want)
    close(l1, l2)
    moved = jax.tree.map(lambda a, b: float(jnp.abs(a - b).max()), got, params)
    assert min(jax.tree.leaves(moved)) > 1e-4


def test_global_clipping_is_per_layer_when_fused():
    """Documented difference: guards against calling the two equivalent."""
    params, batches = setup()
    fns = model.make_fns(HEADS)
    opt = optax.chain(optax.clip_by_global_norm(1e-3), optax.sgd(1.0))
    want, _ = train(make_plain_step(*fns, opt), params, opt.init(params), batches)
    got, _ = train(make_fused_step(*fns, opt), params, init_state(opt, params), batches)
    with pytest.raises(AssertionError):
        close(got, want)


@pytest.mark.parametrize("threshold", [0.001, 100.0])
def test_two_pass_global_clip_matches_reference_including_tied_embedding(threshold):
    params, batches = setup()
    fns = model.make_fns(HEADS)
    opt = optax.sgd(0.25, momentum=0.9)
    clipped = optax.chain(optax.clip_by_global_norm(threshold), opt)
    want, losses = train(make_plain_step(*fns, clipped), params, clipped.init(params), batches)
    fused = make_fused_step(*fns, opt, max_grad_norm=threshold)
    got, actual = train(fused, params, init_state(opt, params), batches)
    close(actual, losses)
    close(got, want)


def test_unrolled_is_an_equivalent_baseline():
    params, batches = setup()
    fns = model.make_fns(HEADS)
    opt = optax.adamw(1e-3)
    want, losses = train(make_plain_step(*fns, opt), params, opt.init(params), batches)
    tree = unstack(params)
    got, actual = train(make_plain_step(*fns, opt, scanned=False), tree, opt.init(tree), batches)
    close(got, unstack(want))
    close(actual, losses)


@pytest.mark.parametrize("unroll", [2, True])
def test_saved_activations_match_checkpointed_scan(unroll):
    params, batches = setup()
    fns = model.make_fns(HEADS)
    opt = optax.adamw(1e-3)
    state = opt.init(params)
    want, losses = train(make_plain_step(*fns, opt), params, state, batches)
    step = make_plain_step(*fns, opt, remat=False, unroll=unroll)
    got, actual = train(step, params, state, batches)
    close(got, want)
    close(actual, losses)


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf")])
def test_invalid_norm_never_silently_disables_clipping(value):
    with pytest.raises(ValueError, match="positive and finite"):
        make_fused_step(*model.make_fns(HEADS), optax.sgd(0.1), max_grad_norm=value)


def test_zero_gradient_clipping_keeps_parameters_finite():
    params, batches = setup()
    embed, layer, _ = model.make_fns(HEADS)
    opt = optax.sgd(0.1)
    step = make_fused_step(embed, layer, lambda p, x, b: jnp.sum(0 * x), opt, max_grad_norm=1.0)
    got, losses = train(step, params, init_state(opt, params), batches[:1])
    close(got, params)
    assert losses == [0.0]


@pytest.mark.parametrize("max_size", [0, 40, 10**9])
def test_flatten_small_matches_plain(max_size):
    tree = {"a": jnp.ones((3, 4)), "b": [jnp.full(40, 2.0), jnp.ones((9, 9))],
            "c": jnp.ones(5, jnp.float32), "d": jnp.array(3.0)}
    plain, packed = optax.adamw(1e-2), flatten_small(optax.adamw(1e-2), max_size)
    p1 = p2 = tree
    s1, s2 = plain.init(p1), packed.init(p2)
    for i in range(3):
        g = jax.tree.map(lambda x: jnp.arange(x.size, dtype=x.dtype).reshape(x.shape) + i, tree)
        u1, s1 = plain.update(g, s1, p1)
        u2, s2 = packed.update(g, s2, p2)
        assert jax.tree.map(lambda x: (x.shape, x.dtype), u1) == jax.tree.map(lambda x: (x.shape, x.dtype), u2)
        p1, p2 = optax.apply_updates(p1, u1), optax.apply_updates(p2, u2)
    close(p1, p2, 1e-6)
