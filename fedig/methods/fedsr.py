"""FedSR: Simple Representation learning for Domain Generalization in FL.

Reference: Nguyen et al., NeurIPS 2022.
Implements the probabilistic representation framework with L2-norm (L2R) and
Conditional Mutual Information (CMI) regularizers using per-class reference tracking.
"""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import (
    BaseFederatedMethod,
    compute_loss,
    preprocess_model_input,
)
from fedig.models.fedsr_model import FedSRModel


class FedSRState(NamedTuple):
    # Running class statistics per client: shape (K, num_classes, z_dim)
    class_mus: jnp.ndarray
    class_log_vars: jnp.ndarray


def compute_l2r_loss(z: jnp.ndarray) -> jnp.ndarray:
    """L2-norm regularizer on representation z."""
    return jnp.mean(jnp.square(z))


def compute_cmi_loss(
    mu: jnp.ndarray,
    log_var: jnp.ndarray,
    labels: jnp.ndarray,
    class_mus: jnp.ndarray,
    class_log_vars: jnp.ndarray,
) -> jnp.ndarray:
    """Upper bound regularizer on Conditional Mutual Information KL(q(z|x) || r(z|y))."""
    c_mu = class_mus[labels]
    c_log_var = class_log_vars[labels]
    c_sigma_sq = jnp.exp(c_log_var)
    sigma_sq = jnp.exp(log_var)

    kl_per_dim = 0.5 * (c_log_var - log_var + (sigma_sq + jnp.square(mu - c_mu)) / (c_sigma_sq + 1e-8) - 1.0)
    return jnp.mean(jnp.sum(kl_per_dim, axis=-1))


def update_class_stats(
    mu: jnp.ndarray,
    log_var: jnp.ndarray,
    labels: jnp.ndarray,
    class_mus: jnp.ndarray,
    class_log_vars: jnp.ndarray,
    num_classes: int,
    momentum: float = 0.9,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Update running per-class mean and log-variance statistics."""
    new_mus = []
    new_log_vars = []
    for c in range(num_classes):
        mask = (labels == c)[:, None]
        count = jnp.sum(mask)
        batch_mu_c = jnp.sum(mu * mask, axis=0) / jnp.maximum(count, 1.0)
        batch_log_var_c = jnp.sum(log_var * mask, axis=0) / jnp.maximum(count, 1.0)

        updated_mu = jnp.where(
            count > 0,
            momentum * class_mus[c] + (1.0 - momentum) * batch_mu_c,
            class_mus[c],
        )
        updated_log_var = jnp.where(
            count > 0,
            momentum * class_log_vars[c] + (1.0 - momentum) * batch_log_var_c,
            class_log_vars[c],
        )
        new_mus.append(updated_mu)
        new_log_vars.append(updated_log_var)

    return jnp.stack(new_mus, axis=0), jnp.stack(new_log_vars, axis=0)


class FedSR(BaseFederatedMethod):
    """FedSR federated learning algorithm with representation simplicity regularization."""

    def __init__(
        self,
        model: FedSRModel,
        num_clients: int,
        num_classes: int = 2,
        z_dim: int = 128,
        l2r_coeff: float = 1e-2,
        cmi_coeff: float = 5e-4,
        stats_momentum: float = 0.9,
        learning_rate: float = 0.01,
        optimizer: optax.GradientTransformation | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
        loss_type: str = "cross_entropy",
        normalize_mean: jnp.ndarray | None = None,
        normalize_std: jnp.ndarray | None = None,
    ):
        super().__init__(
            model,
            num_clients,
            learning_rate,
            optimizer,
            compute_dtype=compute_dtype,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        self.num_classes = num_classes
        self.z_dim = z_dim
        self.l2r_coeff = l2r_coeff
        self.cmi_coeff = cmi_coeff
        self.stats_momentum = stats_momentum
        self.loss_type = loss_type

        def client_loss_and_grad(params, x_c, y_c, rng_c, c_mus, c_log_vars):
            x_c_prep = preprocess_model_input(
                x_c,
                target_dtype=self.compute_dtype,
                mean=self.normalize_mean,
                std=self.normalize_std,
            )

            def loss_fn(p):
                m = nnx.merge(self.graphdef, p)
                logits, mu, log_var, z = m(x_c_prep, rng=rng_c, return_embedding=True)
                ce = compute_loss(logits, y_c, self.num_classes, loss_type=self.loss_type)
                l2r = compute_l2r_loss(z)
                cmi = compute_cmi_loss(mu, log_var, y_c, c_mus, c_log_vars)
                total = ce + self.l2r_coeff * l2r + self.cmi_coeff * cmi
                return total, (ce, l2r, cmi, mu, log_var)

            (total_loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
            ce, l2r, cmi, mu, log_var = aux
            new_c_mus, new_c_log_vars = update_class_stats(
                mu, log_var, y_c, c_mus, c_log_vars, self.num_classes, self.stats_momentum
            )
            return grads, total_loss, ce, l2r, cmi, new_c_mus, new_c_log_vars

        self._v_client_step = jax.vmap(
            client_loss_and_grad,
            in_axes=(None, 0, 0, 0, 0, 0),
        )

    def init_method_state(self) -> FedSRState:
        class_mus = jnp.zeros((self.num_clients, self.num_classes, self.z_dim), dtype=jnp.float32)
        class_log_vars = jnp.zeros((self.num_clients, self.num_classes, self.z_dim), dtype=jnp.float32)
        return FedSRState(class_mus=class_mus, class_log_vars=class_log_vars)

    def step_round(
        self,
        params: Any,
        opt_state: Any,
        method_state: FedSRState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[Any, Any, FedSRState, dict[str, jnp.ndarray]]:
        client_rngs = jax.random.split(rng, self.num_clients)

        # 1. Parallel client forward, loss, regularizers, and tracker updates
        (
            client_grads,
            total_losses,
            ce_losses,
            l2r_losses,
            cmi_losses,
            new_mus,
            new_log_vars,
        ) = self._v_client_step(
            params,
            x_clients,
            y_clients,
            client_rngs,
            method_state.class_mus,
            method_state.class_log_vars,
        )

        # 2. Server averages client gradients
        aggregated_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), client_grads)

        # 3. Server updates global model parameters
        updates, new_opt_state = self.optimizer.update(aggregated_grad, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        new_method_state = FedSRState(class_mus=new_mus, class_log_vars=new_log_vars)
        metrics = {
            "loss_mean": jnp.mean(total_losses),
            "loss_ce": jnp.mean(ce_losses),
            "loss_l2r": jnp.mean(l2r_losses),
            "loss_cmi": jnp.mean(cmi_losses),
        }
        return new_params, new_opt_state, new_method_state, metrics
