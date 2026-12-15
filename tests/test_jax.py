import jax
import jax.numpy as jnp
import numpy as np
from hypothesis import given, settings, strategies as st

from bughunt.oracle import check, measure

DOC = "https://docs.jax.dev/en/latest/"
jax.config.update("jax_platforms", "cpu")
jax.config.update("jax_enable_x64", True)
scalar = st.floats(-2, 2, width=32)
vector = st.lists(scalar, max_size=10)


def expression(x):
    return jnp.tanh(x) + x * x


def scalar_function(x):
    return (jnp.sin(x) + 0.5 * x**2).sum()


def finite_difference(x, step):
    basis = step * np.eye(len(x), dtype=np.float64)
    return np.asarray([
        (scalar_function(x + delta) - scalar_function(x - delta)) / (2 * step)
        for delta in basis
    ])


compiled = jax.jit(expression)
mapped = jax.vmap(expression)


def roundoff():
    fixed = np.random.default_rng(406).uniform(-2, 2, 100).astype(np.float32)
    sample = fixed.astype(np.float64)
    reference = np.tanh(sample) + sample**2
    return measure(reference, expression(fixed), maximum=2e-6)


@settings(max_examples=18, deadline=None)
@given(values=vector)
def test_jit(values):
    x = jnp.array(values, dtype=jnp.float32)
    check("JAX eager/jit", expression(x), compiled(x), case={"values": values, "dtype": "float32"},
          noise=roundoff(), source=DOC + "_autosummary/jax.jit.html")


@settings(max_examples=18, deadline=None)
@given(values=st.lists(st.tuples(scalar, scalar), min_size=1, max_size=6))
def test_vmap(values):
    x = jnp.array(values, dtype=jnp.float32)
    check("JAX loop/vmap", jnp.stack([expression(row) for row in x]), mapped(x),
          case={"values": values, "dtype": "float32"}, noise=roundoff(),
          source=DOC + "_autosummary/jax.vmap.html")


@settings(max_examples=16, deadline=None)
@given(values=st.lists(scalar, min_size=1, max_size=5))
def test_grad(values):
    fixed = np.array([-1.979, -0.671, 0.01, 1.707], dtype=np.float64)
    step = 2e-5
    noise = measure(np.cos(fixed) + fixed, finite_difference(fixed, step), maximum=1e-7)
    x = jnp.asarray(values, dtype=jnp.float64)
    check("JAX finite difference/grad", finite_difference(x, step), jax.grad(scalar_function)(x),
          case={"values": values, "dtype": "float64", "step": step}, noise=noise,
          source=DOC + "automatic-differentiation.html")
