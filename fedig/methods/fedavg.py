"""FedAvg: Standard Federated Averaging in synchronized FedSGD configuration."""

import jax
import jax.numpy as jnp

from fedig.methods.base import BaseFederatedMethod, TrainState


class FedAvg(BaseFederatedMethod):
    """FedAvg baseline: uniform average of client gradients (one VJP over the vmapped cohort)."""

    def step_round(
        self,
        state: TrainState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        losses, client_model_states, weighted_grad = self.client_vjp(
            self.client_loss, state.params, state.model_state, x_clients, y_clients
        )
        num_clients = losses.shape[0]
        grad = weighted_grad(jnp.full((num_clients,), 1.0 / num_clients))
        new_state = self.server_update(state, grad, client_model_states, state.method_state)
        return new_state, {"loss_mean": jnp.mean(losses), "loss_std": jnp.std(losses)}
