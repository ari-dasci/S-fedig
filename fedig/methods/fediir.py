"""FedIIR: Implicit Invariant Relationships via Inter-Client Gradient Alignment.

Reference: Guo et al., ICML 2023.
Clients compute local classifier gradients, the server computes the consensus
gradient g_omega, and clients penalize deviation: ||nabla_omega R_k - g_omega||^2.
"""

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import BaseFederatedMethod, TrainState, split_model_state
from fedig.models.simple_cnn import StandardClassifier


class FedIIR(BaseFederatedMethod):
    """FedIIR with a fused single pass: one backbone forward per client per round.

    Objective (consensus gradient g_bar treated as a constant, as in the two-phase protocol):
        mean_k [ R_k + 0.5 * gamma * || grad_omega R_k - g_bar ||^2 ],  g_bar = mean_k grad_omega R_k
    """

    def __init__(
        self,
        model: StandardClassifier,
        num_clients: int,
        num_classes: int = 2,
        gamma: float = 1.0,
        learning_rate: float = 0.01,
        optimizer: optax.GradientTransformation | None = None,
        **kwargs,
    ):
        self.clf_graphdef = nnx.graphdef(model.classifier)
        super().__init__(model, num_clients, num_classes, learning_rate, optimizer, **kwargs)
        self.gamma = gamma

    def step_round(
        self,
        state: TrainState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        def objective(p):
            def per_client(model_state, x, y):
                m = nnx.merge(self.graphdef, p, model_state)
                feats = m.backbone(self.preprocess(x))

                def clf_risk(clf_params):
                    logits = nnx.merge(self.clf_graphdef, clf_params)(feats).astype(jnp.float32)
                    return self.loss(logits, y)

                risk, clf_grad = jax.value_and_grad(clf_risk)(p["classifier"])
                return risk, clf_grad, split_model_state(m)

            risks, clf_grads, client_model_states = jax.vmap(per_client, in_axes=(None, 0, 0))(
                state.model_state, x_clients, y_clients
            )
            g_bar = jax.lax.stop_gradient(jax.tree.map(lambda g: jnp.mean(g, axis=0), clf_grads))
            sq_dev = jax.tree.map(
                lambda g, gb: jnp.sum(jnp.square(g - gb).reshape(g.shape[0], -1), axis=1), clf_grads, g_bar
            )
            penalties = sum(jax.tree.leaves(sq_dev))
            totals = risks + 0.5 * self.gamma * penalties
            return jnp.mean(totals), (totals, risks, penalties, client_model_states)

        (_, (totals, risks, penalties, client_model_states)), grad = jax.value_and_grad(objective, has_aux=True)(
            state.params
        )
        new_state = self.server_update(state, grad, client_model_states, state.method_state)
        metrics = {
            "loss_mean": jnp.mean(totals),
            "risk_mean": jnp.mean(risks),
            "penalty_mean": jnp.mean(penalties),
        }
        return new_state, metrics
