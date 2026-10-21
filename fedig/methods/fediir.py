"""FedIIR: Implicit Invariant Relationships via Inter-Client Gradient Alignment.

Reference: Guo et al., ICML 2023.
Clients compute local classifier gradients, the server computes the consensus
gradient g_omega, and clients penalize deviation: ||nabla_omega R_k - g_omega||^2.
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


class FedIIRState(NamedTuple):
    last_global_clf_grad: Any | None


class FedIIR(BaseFederatedMethod):
    """FedIIR federated learning method with second-order gradient alignment penalty."""

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        num_classes: int = 2,
        gamma: float = 1.0,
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
        self.gamma = gamma
        self.loss_type = loss_type

        # Phase 1: Client classifier gradient evaluation
        def client_clf_grad(params, x_c, y_c):
            x_c_prep = preprocess_model_input(
                x_c,
                target_dtype=self.compute_dtype,
                mean=self.normalize_mean,
                std=self.normalize_std,
            )

            def loss_clf(clf_p):
                p_full = {"backbone": params["backbone"], "classifier": clf_p}
                m = nnx.merge(self.graphdef, p_full)
                logits = m(x_c_prep)
                return compute_loss(logits, y_c, self.num_classes, loss_type=self.loss_type)

            return jax.grad(loss_clf)(params["classifier"])

        self._v_client_clf_grad = jax.vmap(client_clf_grad, in_axes=(None, 0, 0))

        # Phase 2: Client regularized loss and gradient computation
        def client_iir_step(params, x_c, y_c, global_clf_g):
            x_c_prep = preprocess_model_input(
                x_c,
                target_dtype=self.compute_dtype,
                mean=self.normalize_mean,
                std=self.normalize_std,
            )

            def iir_obj(p):
                m = nnx.merge(self.graphdef, p)
                risk = compute_loss(m(x_c_prep), y_c, self.num_classes, loss_type=self.loss_type)

                # Inner gradient w.r.t classifier
                def loss_clf_inner(clf_p):
                    p_full = {"backbone": p["backbone"], "classifier": clf_p}
                    m_inner = nnx.merge(self.graphdef, p_full)
                    return compute_loss(m_inner(x_c_prep), y_c, self.num_classes, loss_type=self.loss_type)

                local_clf_g = jax.grad(loss_clf_inner)(p["classifier"])

                # Squared penalty norm over parameter leaves
                local_leaves = jax.tree.leaves(local_clf_g)
                global_leaves = jax.tree.leaves(global_clf_g)
                penalty = sum(jnp.sum(jnp.square(loc - g)) for loc, g in zip(local_leaves, global_leaves))
                total = risk + 0.5 * self.gamma * penalty
                return total, (risk, penalty)

            (total_loss, (risk, penalty)), grads = jax.value_and_grad(iir_obj, has_aux=True)(params)
            return grads, total_loss, risk, penalty

        self._v_client_iir_step = jax.vmap(client_iir_step, in_axes=(None, 0, 0, None))

    def init_method_state(self) -> FedIIRState:
        return FedIIRState(last_global_clf_grad=None)

    def step_round(
        self,
        params: Any,
        opt_state: Any,
        method_state: FedIIRState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[Any, Any, FedIIRState, dict[str, jnp.ndarray]]:
        # Phase 1: Clients evaluate classifier gradients in parallel
        client_clf_grads = self._v_client_clf_grad(params, x_clients, y_clients)

        # Server computes global classifier gradient consensus
        global_clf_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), client_clf_grads)

        # Phase 2: Clients evaluate regularized gradients
        client_grads, total_losses, risks, penalties = self._v_client_iir_step(
            params, x_clients, y_clients, global_clf_grad
        )

        # Server aggregates client gradients uniformly
        aggregated_grad = jax.tree.map(lambda g: jnp.mean(g, axis=0), client_grads)

        # Server updates global model
        updates, new_opt_state = self.optimizer.update(aggregated_grad, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        new_method_state = FedIIRState(last_global_clf_grad=global_clf_grad)
        metrics = {
            "loss_mean": jnp.mean(total_losses),
            "risk_mean": jnp.mean(risks),
            "penalty_mean": jnp.mean(penalties),
        }
        return new_params, new_opt_state, new_method_state, metrics
