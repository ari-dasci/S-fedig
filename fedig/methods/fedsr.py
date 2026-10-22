"""FedSR: Simple Representation learning for Domain Generalization in FL.

Reference: Nguyen et al., NeurIPS 2022.
Implements the probabilistic representation framework with L2-norm (L2R) and
Conditional Mutual Information (CMI) regularizers using per-class reference tracking.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from fedig.methods.base import BaseFederatedMethod, TrainState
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
    kl_per_dim = 0.5 * (
        c_log_var - log_var + (jnp.exp(log_var) + jnp.square(mu - c_mu)) / (jnp.exp(c_log_var) + 1e-8) - 1.0
    )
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
    """EMA update of per-class mean / log-variance; classes absent from the batch are left unchanged."""
    one_hot = jax.nn.one_hot(labels, num_classes, dtype=mu.dtype)  # (B, num_classes)
    counts = jnp.sum(one_hot, axis=0)[:, None]
    denom = jnp.maximum(counts, 1.0)
    batch_mu = one_hot.T @ mu / denom
    batch_log_var = one_hot.T @ log_var / denom
    present = counts > 0
    new_mus = jnp.where(present, momentum * class_mus + (1.0 - momentum) * batch_mu, class_mus)
    new_log_vars = jnp.where(present, momentum * class_log_vars + (1.0 - momentum) * batch_log_var, class_log_vars)
    return new_mus, new_log_vars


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
        **kwargs,
    ):
        super().__init__(model, num_clients, num_classes, learning_rate, optimizer, **kwargs)
        self.z_dim = z_dim
        self.l2r_coeff = l2r_coeff
        self.cmi_coeff = cmi_coeff
        self.stats_momentum = stats_momentum

    def init_method_state(self) -> FedSRState:
        shape = (self.num_clients, self.num_classes, self.z_dim)
        return FedSRState(class_mus=jnp.zeros(shape, jnp.float32), class_log_vars=jnp.zeros(shape, jnp.float32))

    def step_round(
        self,
        state: TrainState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        client_rngs = jax.random.split(rng, x_clients.shape[0])
        stats = state.method_state

        def client_fn(p, model_state, x, y, rng_c, c_mus, c_log_vars):
            (logits, mu, log_var, z), new_model_state = self.apply(p, model_state, x, rng=rng_c, return_embedding=True)
            ce = self.loss(logits, y)
            l2r = compute_l2r_loss(z)
            cmi = compute_cmi_loss(mu, log_var, y, c_mus, c_log_vars)
            total = ce + self.l2r_coeff * l2r + self.cmi_coeff * cmi
            return total, (ce, l2r, cmi, mu, log_var, new_model_state)

        total_losses, aux, weighted_grad = self.client_vjp(
            client_fn,
            state.params,
            state.model_state,
            x_clients,
            y_clients,
            client_rngs,
            stats.class_mus,
            stats.class_log_vars,
        )
        ce, l2r, cmi, mu, log_var, client_model_states = aux

        num_clients = total_losses.shape[0]
        grad = weighted_grad(jnp.full((num_clients,), 1.0 / num_clients))

        update = lambda m, lv, y, cm, clv: update_class_stats(  # noqa: E731
            m, lv, y, cm, clv, self.num_classes, self.stats_momentum
        )
        new_mus, new_log_vars = jax.vmap(update)(mu, log_var, y_clients, stats.class_mus, stats.class_log_vars)

        new_state = self.server_update(state, grad, client_model_states, FedSRState(new_mus, new_log_vars))
        metrics = {
            "loss_mean": jnp.mean(total_losses),
            "loss_ce": jnp.mean(ce),
            "loss_l2r": jnp.mean(l2r),
            "loss_cmi": jnp.mean(cmi),
        }
        return new_state, metrics
