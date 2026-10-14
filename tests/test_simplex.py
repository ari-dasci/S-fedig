"""Unit tests for bounded simplex projection and dual KKT solver."""

import jax.numpy as jnp

from fedig.optim.simplex import (
    apply_lambda_momentum,
    compute_kkt_lambdas,
    project_to_bounded_simplex,
)


def test_project_to_bounded_simplex_standard():
    v = jnp.array([0.5, 0.8, -0.3], dtype=jnp.float32)
    lambda_min = -0.1
    p = project_to_bounded_simplex(v, lambda_min=lambda_min)

    # Must sum to 1.0
    assert jnp.allclose(jnp.sum(p), 1.0, atol=1e-5)
    # Must respect lower bound
    assert jnp.all(p >= lambda_min - 1e-6)


def test_project_to_bounded_simplex_zero_bound():
    # Standard probability simplex: lambda_min = 0.0
    v = jnp.array([1.2, -0.5, 0.3], dtype=jnp.float32)
    p = project_to_bounded_simplex(v, lambda_min=0.0)

    assert jnp.allclose(jnp.sum(p), 1.0, atol=1e-5)
    assert jnp.all(p >= -1e-6)


def test_project_to_bounded_simplex_degenerate():
    # If lambda_min >= 1/K, must return uniform distribution
    K = 4
    v = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
    p = project_to_bounded_simplex(v, lambda_min=1.0 / K)
    assert jnp.allclose(p, 1.0 / K, atol=1e-5)


def test_compute_kkt_lambdas_unconstrained_sum():
    losses = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    mu = 0.1
    K = len(losses)
    # Unconstrained mode: sum must be identically 1.0 because losses are mean-centered
    lambdas = compute_kkt_lambdas(losses, mu=mu, lambda_min=-10.0, use_projection=False)
    assert len(lambdas) == K
    assert jnp.allclose(jnp.sum(lambdas), 1.0, atol=1e-5)
    # Higher loss client must receive higher weight
    assert lambdas[3] > lambdas[0]


def test_compute_kkt_lambdas_projected():
    losses = jnp.array([0.1, 5.0, 0.2], dtype=jnp.float32)
    mu = 0.01  # aggressive shift
    lambda_min = -0.5
    lambdas = compute_kkt_lambdas(losses, mu=mu, lambda_min=lambda_min, use_projection=True)
    assert jnp.allclose(jnp.sum(lambdas), 1.0, atol=1e-5)
    assert jnp.all(lambdas >= lambda_min - 1e-6)


def test_apply_lambda_momentum():
    prev = jnp.array([0.2, 0.3, 0.5], dtype=jnp.float32)
    cand = jnp.array([0.4, 0.4, 0.2], dtype=jnp.float32)
    beta = 0.5
    blended = apply_lambda_momentum(prev, cand, beta=beta, lambda_min=-0.1, use_projection=True)
    assert jnp.allclose(jnp.sum(blended), 1.0, atol=1e-5)
    assert jnp.all(blended >= -0.1 - 1e-6)
