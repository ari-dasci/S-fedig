"""Centralized V-REx (Variance Risk Extrapolation) Baseline in Flax NNX.

Reference: Krueger et al., ICML 2021.
Optimizes the mean environment risk plus a weighted variance penalty across environments:
    L_VReX = Mean_e(R_e) + beta * Var_e(R_e)
"""

from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import (
    compute_loss,
    preprocess_model_input,
)


def compute_vrex_loss(
    logits_per_env: list[jnp.ndarray] | jnp.ndarray,
    labels_per_env: list[jnp.ndarray] | jnp.ndarray,
    num_classes: int,
    variance_weight: float = 1.0,
    ddof: int = 1,
    loss_type: str = "cross_entropy",
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute V-REx objective from per-environment logits and labels.

    Args:
        logits_per_env: shape (E, B, C) or list of (B_e, C)
        labels_per_env: shape (E, B) or list of (B_e,)
        num_classes: number of output classes
        variance_weight: weight beta for environmental variance penalty
        ddof: delta degrees of freedom for variance penalty (default 1, ddof=1 per Krueger et al.)
        loss_type: loss function ('cross_entropy' or 'focal')

    Returns:
        (vrex_objective, mean_risk, variance_risk)
    """
    if isinstance(logits_per_env, jnp.ndarray) and logits_per_env.ndim == 3:
        # Vectorized across environments: (E, B, C)
        def env_loss(log_e, lab_e):
            return compute_loss(log_e, lab_e, num_classes, loss_type=loss_type)

        env_losses = jax.vmap(env_loss)(logits_per_env, labels_per_env)
    else:
        env_losses = jnp.stack(
            [compute_loss(lg, y, num_classes, loss_type=loss_type) for lg, y in zip(logits_per_env, labels_per_env)]
        )

    mean_risk = jnp.mean(env_losses)
    num_e = env_losses.shape[0]
    actual_ddof = ddof if num_e > ddof else 0
    var_risk = jnp.var(env_losses, ddof=actual_ddof)
    objective = mean_risk + variance_weight * var_risk
    return objective, mean_risk, var_risk


class CentralizedVReX:
    """Centralized V-REx trainer for multi-environment out-of-distribution learning."""

    def __init__(
        self,
        model: nnx.Module,
        num_classes: int = 2,
        num_envs: int = 2,
        learning_rate: float = 0.01,
        variance_weight: float = 1.0,
        ddof: int = 1,
        optimizer: optax.GradientTransformation | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        loss_type: str = "cross_entropy",
        normalize_mean: jnp.ndarray | None = None,
        normalize_std: jnp.ndarray | None = None,
    ):
        self.num_classes = num_classes
        self.num_envs = num_envs
        self.learning_rate = learning_rate
        self.variance_weight = variance_weight
        self.ddof = ddof
        self.compute_dtype = compute_dtype
        self.loss_type = loss_type
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
        self.optimizer = optimizer if optimizer is not None else optax.adam(learning_rate)

        self.graphdef, self.params = nnx.split(model, nnx.Param)
        self.opt_state = self.optimizer.init(self.params)

        def loss_and_metrics_fn(params, x_envs, y_envs):
            m = nnx.merge(self.graphdef, params)
            if isinstance(x_envs, jnp.ndarray):
                x_envs_prep = preprocess_model_input(
                    x_envs,
                    target_dtype=self.compute_dtype,
                    mean=self.normalize_mean,
                    std=self.normalize_std,
                )
                if x_envs_prep.ndim == 5:
                    # Shape (E, B, H, W, C) -> forward per environment
                    def fwd_env(x_e):
                        return m(x_e)

                    logits = jax.vmap(fwd_env)(x_envs_prep)
                else:
                    logits = m(x_envs_prep)
            else:
                x_envs_prep = [
                    preprocess_model_input(
                        x_e,
                        target_dtype=self.compute_dtype,
                        mean=self.normalize_mean,
                        std=self.normalize_std,
                    )
                    for x_e in x_envs
                ]
                logits = [m(x_e) for x_e in x_envs_prep]

            obj, mean_r, var_r = compute_vrex_loss(
                logits, y_envs, self.num_classes, self.variance_weight, ddof=self.ddof, loss_type=self.loss_type
            )
            return obj, (mean_r, var_r)

        self._loss_grad_fn = jax.value_and_grad(loss_and_metrics_fn, has_aux=True)

    def train_step(
        self,
        params: Any,
        opt_state: Any,
        x_envs: jnp.ndarray | list[jnp.ndarray],
        y_envs: jnp.ndarray | list[jnp.ndarray],
    ) -> tuple[Any, Any, dict[str, jnp.ndarray]]:
        """Perform one training update step minimizing the V-REx objective."""
        (objective, (mean_risk, var_risk)), grads = self._loss_grad_fn(params, x_envs, y_envs)
        updates, new_opt_state = self.optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        metrics = {
            "loss_vrex": objective,
            "loss_mean": mean_risk,
            "loss_variance": var_risk,
        }
        return new_params, new_opt_state, metrics


__all__ = [
    "CentralizedVReX",
    "compute_vrex_loss",
]
