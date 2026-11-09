"""Centralized V-REx (Variance Risk Extrapolation) Baseline in Flax NNX.

Reference: Krueger et al., ICML 2021.
Optimizes the mean environment risk plus a weighted variance penalty across environments:
    L_VReX = Mean_e(R_e) + beta * Var_e(R_e)
"""

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import BaseFederatedMethod, TrainState


def vrex_objective(
    env_losses: jnp.ndarray,
    variance_weight: float = 1.0,
    ddof: int = 1,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """V-REx objective from per-environment risks. Returns (objective, mean_risk, variance_risk)."""
    num_envs = env_losses.shape[0]
    mean_risk = jnp.mean(env_losses)
    var_risk = jnp.var(env_losses, ddof=ddof if num_envs > ddof else 0)
    return mean_risk + variance_weight * var_risk, mean_risk, var_risk


class CentralizedVReX(BaseFederatedMethod):
    """Centralized V-REx trainer; each "client" of a round is one training environment."""

    def __init__(
        self,
        model: nnx.Module,
        num_envs: int = 2,
        num_classes: int = 2,
        learning_rate: float = 0.01,
        variance_weight: float = 1.0,
        ddof: int = 1,
        optimizer: optax.GradientTransformation | None = None,
        **kwargs,
    ):
        super().__init__(model, num_envs, num_classes, learning_rate, optimizer, **kwargs)
        self.variance_weight = variance_weight
        self.ddof = ddof

    def step_round(
        self,
        state: TrainState,
        x_envs: jnp.ndarray,
        y_envs: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        env_losses, env_model_states, weighted_grad = self.client_vjp(
            self.client_loss, state.params, state.model_state, x_envs, y_envs
        )

        # Penalty annealing as in the IRM / V-REx code: weight 1 before penalty_anneal_rounds, then the full weight
        # with the objective divided by it (when > 1) to keep the gradient scale. Without annealing the objective
        # is not rescaled, as in the earlier tuned runs.
        penalty_on = self.penalty_on(state)
        weight = jnp.where(penalty_on, self.variance_weight, 1.0)
        scale = jnp.maximum(weight, 1.0) if self.penalty_anneal_rounds > 0 else 1.0

        # d objective / d R_e gives the per-environment weights of the chain rule.
        def objective_fn(losses):
            objective, mean_risk, var_risk = vrex_objective(losses, weight, self.ddof)
            return objective / scale, (objective, mean_risk, var_risk)

        env_weights, (objective, mean_risk, var_risk) = jax.grad(objective_fn, has_aux=True)(env_losses)
        grad = weighted_grad(env_weights)
        new_state = self.server_update(state, grad, env_model_states, state.method_state)
        metrics = {
            "loss_vrex": objective,
            "loss_mean": mean_risk,
            "loss_variance": var_risk,
            "penalty_active": penalty_on.astype(jnp.float32),
        }
        return new_state, metrics
