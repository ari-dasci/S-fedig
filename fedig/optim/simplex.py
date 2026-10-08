"""Bounded simplex projection and dual KKT solver for FedIG."""

import jax.numpy as jnp


def project_to_bounded_simplex(v: jnp.ndarray, lambda_min: float = -0.1) -> jnp.ndarray:
    """Project vector v onto the bounded simplex: sum(p) == 1 and p_i >= lambda_min.

    Solves:
        min_p 0.5 * ||p - v||_2^2
        s.t.  sum(p) == 1,  p_i >= lambda_min for all i in [1..K].
    """
    K = v.shape[0]
    remaining_mass = 1.0 - (K * lambda_min)

    # Edge case: if lambda_min >= 1/K, the only feasible solution is uniform 1/K
    if remaining_mass <= 0.0:
        return jnp.full((K,), 1.0 / K, dtype=v.dtype)

    shifted = v - lambda_min
    sorted_shifted = jnp.sort(shifted)[::-1]
    cumsum_sorted = jnp.cumsum(sorted_shifted)
    indices = jnp.arange(1, K + 1, dtype=v.dtype)
    taus = (cumsum_sorted - remaining_mass) / indices

    valid = sorted_shifted > taus
    rho = jnp.sum(valid)
    tau_star = taus[jnp.maximum(rho - 1, 0)]
    projected = jnp.maximum(shifted - tau_star, 0.0) + lambda_min
    return projected


def compute_kkt_lambdas(
    losses: jnp.ndarray,
    mu: float,
    lambda_min: float = -0.1,
    use_projection: bool = True,
) -> jnp.ndarray:
    """Compute dual adversarial client weights via closed-form KKT solution.

    Interior solution:
        lambda_k* = 1/K + (losses_k - mean_loss) / (2 * mu * K)

    Because (losses_k - mean_loss) sums to 0, sum(lambda_k*) is identically 1.
    If use_projection is True, projects onto {lambda | sum(lambda)=1, lambda_i >= lambda_min}.
    """
    K = losses.shape[0]
    mean_loss = jnp.mean(losses)
    unconstrained = (1.0 / K) + (losses - mean_loss) / (2.0 * mu * K)

    if use_projection:
        return project_to_bounded_simplex(unconstrained, lambda_min)
    return unconstrained


def apply_lambda_momentum(
    prev_lambdas: jnp.ndarray,
    new_cand_lambdas: jnp.ndarray,
    beta: float,
    lambda_min: float = -0.1,
    use_projection: bool = True,
) -> jnp.ndarray:
    """Apply round-level exponential momentum to client weights lambda."""
    blended = beta * prev_lambdas + (1.0 - beta) * new_cand_lambdas
    if use_projection:
        return project_to_bounded_simplex(blended, lambda_min)
    return blended
