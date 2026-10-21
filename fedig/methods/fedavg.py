"""FedAvg: Standard Federated Averaging in synchronized FedSGD configuration."""

from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import (
    BaseFederatedMethod,
    compute_loss,
    preprocess_model_input,
)


class FedAvg(BaseFederatedMethod):
    """FedAvg baseline with synchronized client gradient averaging via JAX vmap."""

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        num_classes: int = 2,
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
        self.loss_type = loss_type

        # Vectorized client loss and gradient function
        def client_loss_and_grad(params, x_c, y_c):
            x_c_prep = preprocess_model_input(
                x_c,
                target_dtype=self.compute_dtype,
                mean=self.normalize_mean,
                std=self.normalize_std,
            )

            def loss_fn(p):
                m = nnx.merge(self.graphdef, p)
                logits = m(x_c_prep)
                return compute_loss(logits, y_c, self.num_classes, loss_type=self.loss_type)

            return jax.value_and_grad(loss_fn)(params)

        self._v_client_step = jax.vmap(client_loss_and_grad, in_axes=(None, 0, 0))

    def init_method_state(self) -> None:
        return None

    def step_round(
        self,
        params: Any,
        opt_state: Any,
        method_state: Any,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[Any, Any, Any, dict[str, jnp.ndarray]]:
        # 1. Parallel client loss & gradient evaluation via vmap
        losses, client_grads = self._v_client_step(params, x_clients, y_clients)

        # 2. Server averages client gradients uniformly
        aggregated_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), client_grads)

        # 3. Server updates global model parameters
        updates, new_opt_state = self.optimizer.update(aggregated_grad, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        metrics = {
            "loss_mean": jnp.mean(losses),
            "loss_std": jnp.std(losses),
        }
        return new_params, new_opt_state, method_state, metrics
