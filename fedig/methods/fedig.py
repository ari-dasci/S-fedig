"""FedIG: Federated Domain Generalization via Invariance & Adversarial Reweighting.

Implements the chi^2-regularized bounded minimax dual optimization with closed-form
KKT solver, bounded simplex projection (lambda >= lambda_min), and round momentum.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.methods.base import BaseFederatedMethod, TrainState
from fedig.optim.simplex import apply_lambda_momentum, compute_kkt_lambdas


class FedIGState(NamedTuple):
    lambdas: jnp.ndarray  # shape: (K,)


class FedIG(BaseFederatedMethod):
    """Federated Domain Generalization via Invariances (FedIG).

    Solves the inner minimax dual problem:
        max_{lambda in Delta_K(lambda_min)} sum_i lambda_i * ell_i - mu * chi^2(lambda || m_bar)
    with bounded simplex projection and round-level momentum. The aggregated gradient
    sum_k lambda_k * grad ell_k is obtained from a single VJP with cotangent lambda.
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
        use_projection: bool = True,
        optimizer: optax.GradientTransformation | None = None,
        **kwargs,
    ):
        super().__init__(model, num_clients, num_classes, learning_rate, optimizer, **kwargs)
        self.mu = mu
        self.lambda_min = lambda_min
        self.beta = beta
        self.use_projection = use_projection
        # V-REx weight (ddof=1) with the same chain-rule weights: lambda_k - 1/K = (l_k - mean) / (2 mu K) equals
        # d(w Var)/dl_k = 2 w (l_k - mean) / (K - 1), so w = (K - 1) / (4 mu K) (1 / (8 mu) at K = 2).
        self.vrex_weight = (num_clients - 1) / (4.0 * mu * num_clients)

    def init_method_state(self) -> FedIGState:
        return FedIGState(lambdas=jnp.full((self.num_clients,), 1.0 / self.num_clients, dtype=jnp.float32))

    def step_round(
        self,
        state: TrainState,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[TrainState, dict[str, jnp.ndarray]]:
        # 1. Parallel client forward pass (vmap) with a deferred backward pass
        losses, client_model_states, weighted_grad = self.client_vjp(
            self.client_loss, state.params, state.model_state, x_clients, y_clients
        )

        # 2. Server updates adversarial weights lambda via closed-form KKT + round momentum
        cand_lambdas = compute_kkt_lambdas(losses, self.mu, self.lambda_min, self.use_projection)
        lambdas = apply_lambda_momentum(
            state.method_state.lambdas, cand_lambdas, self.beta, self.lambda_min, self.use_projection
        )
        # Penalty annealing (IRM / V-REx): uniform weights (FedAvg) before penalty_anneal_rounds. The stored
        # momentum state stays uniform too, so the momentum starts from 1/K when the penalty switches on.
        penalty_on = self.penalty_on(state)
        lambdas = jnp.where(penalty_on, lambdas, jnp.full_like(lambdas, 1.0 / self.num_clients))

        # With annealing, divide the update by the V-REx-equivalent weight once the penalty is on (if > 1), as V-REx /
        # IRM divide their objective, so the gradient keeps its scale. Without it the gradient jumps by ~w * loss gap
        # at the switch while Adam's second moment still holds the FedAvg scale, and the oversized steps derail
        # training (CMNIST: 0.46 vs 0.67 test). The stored lambdas stay on the simplex; only the update is scaled.
        scale = jnp.where(penalty_on, max(self.vrex_weight, 1.0), 1.0) if self.penalty_anneal_rounds > 0 else 1.0

        # 3. Backward pass with cotangent lambda == sum_k lambda_k * grad ell_k
        grad = weighted_grad(lambdas / scale)
        new_state = self.server_update(state, grad, client_model_states, FedIGState(lambdas=lambdas))
        metrics = {
            "loss_mean": jnp.mean(losses),
            "loss_std": jnp.std(losses),
            "lambda_min_val": jnp.min(lambdas),
            "lambda_max_val": jnp.max(lambdas),
            "lambda_std": jnp.std(lambdas),
            "lambda_extrapolation": jnp.sum(lambdas < 0.0),
            "penalty_active": penalty_on.astype(jnp.float32),
        }
        return new_state, metrics
