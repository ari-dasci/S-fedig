"""FedIG: Federated Domain Generalization via Invariance & Adversarial Reweighting.

Implements the chi^2-regularized bounded minimax dual optimization with closed-form
KKT solver, bounded simplex projection (lambda >= lambda_min), and round momentum.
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
from fedig.optim.simplex import apply_lambda_momentum, compute_kkt_lambdas


class FedIGState(NamedTuple):
    lambdas: jnp.ndarray  # shape: (K,)


class FedIG(BaseFederatedMethod):
    """Federated Domain Generalization via Invariances (FedIG).

    Solves the inner minimax dual problem:
        max_{lambda in Delta_K(lambda_min)} sum_i lambda_i * ell_i - mu * chi^2(lambda || m_bar)
    with bounded simplex projection and round-level momentum.
    """

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        num_classes: int = 2,
        learning_rate: float = 0.01,
        mu: float = 0.05,
        lambda_min: float = -10.0,
        beta: float = 0.5,
        weight_decay: float = 0.0,
        use_projection: bool = True,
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
        self.mu = mu
        self.lambda_min = lambda_min
        self.beta = beta
        self.weight_decay = weight_decay
        self.use_projection = use_projection
        self.loss_type = loss_type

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

    def init_method_state(self) -> FedIGState:
        # Uniform initial client weights 1/K
        init_lambdas = jnp.full((self.num_clients,), 1.0 / self.num_clients, dtype=jnp.float32)
        return FedIGState(lambdas=init_lambdas)

    def step_round(
        self,
        params: Any,
        opt_state: Any,
        method_state: FedIGState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[Any, Any, FedIGState, dict[str, jnp.ndarray]]:
        # 1. Parallel client loss & gradient evaluation via vmap
        losses, client_grads = self._v_client_step(params, x_clients, y_clients)

        # 2. Server updates adversarial weights lambda via closed-form KKT
        cand_lambdas = compute_kkt_lambdas(
            losses=losses,
            mu=self.mu,
            lambda_min=self.lambda_min,
            use_projection=self.use_projection,
        )

        # 3. Apply round-level exponential momentum
        new_lambdas = apply_lambda_momentum(
            prev_lambdas=method_state.lambdas,
            new_cand_lambdas=cand_lambdas,
            beta=self.beta,
            lambda_min=self.lambda_min,
            use_projection=self.use_projection,
        )

        # 4. Aggregate client gradients with adversarial weights
        aggregated_grad = jax.tree.map(lambda g: jnp.tensordot(new_lambdas, g, axes=(0, 0)), client_grads)

        # 5. Add weight decay if specified (2 * gamma * params)
        if self.weight_decay > 0.0:
            aggregated_grad = jax.tree.map(lambda g, p: g + 2.0 * self.weight_decay * p, aggregated_grad, params)

        # 6. Global model update
        updates, new_opt_state = self.optimizer.update(aggregated_grad, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        new_method_state = FedIGState(lambdas=new_lambdas)
        metrics = {
            "loss_mean": jnp.mean(losses),
            "loss_std": jnp.std(losses),
            "lambda_min_val": jnp.min(new_lambdas),
            "lambda_max_val": jnp.max(new_lambdas),
            "lambda_std": jnp.std(new_lambdas),
            "lambda_extrapolation": jnp.sum(new_lambdas < 0.0),
        }
        return new_params, new_opt_state, new_method_state, metrics
