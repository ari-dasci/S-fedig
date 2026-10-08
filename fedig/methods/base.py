"""Base classes and evaluation utilities for Federated Learning methods in Flax NNX."""

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx


def cross_entropy_loss(logits: jnp.ndarray, labels: jnp.ndarray, num_classes: int) -> jnp.ndarray:
    """Standard multi-class cross-entropy loss."""
    one_hot = jax.nn.one_hot(labels, num_classes)
    log_probs = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))


def compute_accuracy(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Compute classification accuracy."""
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)


def evaluate_model(
    graphdef: nnx.GraphDef,
    params: Any,
    x: jnp.ndarray,
    y: jnp.ndarray,
    num_classes: int,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Evaluate model on dataset (x, y) in minibatches to avoid OOM."""
    m = nnx.merge(graphdef, params)
    n_samples = x.shape[0]

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for i in range(0, n_samples, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = m(xb)
        loss = cross_entropy_loss(logits, yb, num_classes)
        acc = compute_accuracy(logits, yb)

        total_loss += float(loss) * len(xb)
        total_acc += float(acc) * len(xb)
        n_batches += 1

    denom = max(n_samples, 1)
    return total_loss / denom, total_acc / denom


class BaseFederatedMethod(ABC):
    """Abstract base class for Federated Domain Generalization methods."""

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        learning_rate: float = 0.01,
        optimizer: optax.GradientTransformation | None = None,
    ):
        self.num_clients = num_clients
        self.learning_rate = learning_rate
        self.optimizer = optimizer if optimizer is not None else optax.adam(learning_rate)

        # Split model into graph definition and parameter PyTree
        self.graphdef, self.params = nnx.split(model, nnx.Param)
        self.opt_state = self.optimizer.init(self.params)

    @abstractmethod
    def init_method_state(self) -> Any:
        """Initialize method-specific server or client states."""

    @abstractmethod
    def step_round(
        self,
        params: Any,
        opt_state: Any,
        method_state: Any,
        x_clients: jnp.ndarray,
        y_clients: jnp.ndarray,
        rng: jax.Array,
    ) -> tuple[Any, Any, Any, dict[str, jnp.ndarray]]:
        """Execute one complete synchronized communication round."""
