import jax.numpy as jnp
import numpy as np
import pytest

import fast_optax as fast
import step_study as study


def test_summary_reports_samples_median_and_p95():
    result = study.summary([1.0, 2.0, 3.0, 4.0])
    assert result == {"ms": [1.0, 2.0, 3.0, 4.0], "median": 2.5, "p95": pytest.approx(3.85)}


@pytest.mark.parametrize("expected, observed, message", [
    ({"x": jnp.ones(2)}, {"y": jnp.ones(2)}, "structure mismatch"),
    ({"x": jnp.ones(2)}, {"x": jnp.ones(3)}, "shape/dtype mismatch"),
    ({"x": jnp.ones(2, jnp.float32)}, {"x": np.ones(2, np.float64)}, "shape/dtype mismatch"),
    ({"x": jnp.ones(1)}, {"x": jnp.array([jnp.nan])}, "nonfinite state"),
    ({"x": jnp.zeros(1)}, {"x": jnp.ones(1)}, "out of tolerance"),
])
def test_compare_rejects_invalid_or_different_trees(expected, observed, message):
    with pytest.raises(ValueError, match=message):
        study.compare(expected, observed)


def test_compare_returns_max_absolute_error_for_close_values():
    assert study.compare({"x": np.array([1.0, 2.0])},
                         {"x": np.array([1.0, 2.000001])}) == pytest.approx(1e-6)


def test_canonical_separate_stacks_independent_layer_states():
    params = fast.Params({"w": jnp.array([1.0])},
                         ({"w": jnp.array([2.0])}, {"w": jnp.array([3.0])}))
    adam = type("Adam", (), {})()
    adam.count = jnp.array(7)
    adam.mu, adam.nu = params, params
    state = (adam,)

    got = study.canonical("separate", params, state)
    assert got[1] == 7
    np.testing.assert_array_equal(got[0].layers["w"], [[2.0], [3.0]])
    np.testing.assert_array_equal(got[2].layers["w"], [[2.0], [3.0]])
    np.testing.assert_array_equal(got[3].layers["w"], [[2.0], [3.0]])


def test_canonical_fused_checks_counts_and_converts_layout():
    params = fast.Params({"w": jnp.array([1.0])}, {"w": jnp.array([[2.0], [3.0]])})
    outer = type("Adam", (), {})()
    outer.count, outer.mu, outer.nu = jnp.array(4), {"w": jnp.array([5.0])}, {"w": jnp.array([6.0])}
    layers = type("Adam", (), {})()
    layers.count = jnp.array([4, 4])
    layers.mu, layers.nu = {"w": jnp.array([[7.0], [8.0]])}, {"w": jnp.array([[9.0], [10.0]])}

    state = fast.State((outer,), (layers,))
    got = study.canonical("fused", params, state)
    assert got[1] == 4
    np.testing.assert_array_equal(got[2].outer["w"], [5.0])
    np.testing.assert_array_equal(got[2].layers["w"], [[7.0], [8.0]])
    np.testing.assert_array_equal(got[3].layers["w"], [[9.0], [10.0]])

    layers.count = jnp.array([4, 5])
    with pytest.raises(ValueError, match="divergent layer counts"):
        study.canonical("fused", params, state)
