"""Base classes and evaluation utilities for Federated Learning methods in Flax NNX."""

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

ISIC2019_FLAMBY_ALPHA = jnp.array(
    [5.5813, 2.0472, 7.0204, 26.1194, 9.5369, 101.0707, 92.5224, 38.3443],
    dtype=jnp.float32,
)


def cross_entropy_loss(logits: jnp.ndarray, labels: jnp.ndarray, num_classes: int) -> jnp.ndarray:
    """Standard multi-class cross-entropy loss."""
    one_hot = jax.nn.one_hot(labels, num_classes)
    log_probs = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.sum(one_hot * log_probs, axis=-1))


def weighted_focal_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
) -> jnp.ndarray:
    """Weighted Focal Loss as formulated in FLamby for ISIC-2019."""
    if alpha is None:
        alpha = ISIC2019_FLAMBY_ALPHA
    one_hot = jax.nn.one_hot(labels, logits.shape[-1], dtype=logits.dtype)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    logpt = jnp.sum(log_probs * one_hot, axis=-1)
    pt = jnp.exp(logpt)
    at = alpha[labels]
    loss = -at * ((1.0 - pt) ** gamma) * logpt
    return jnp.mean(loss)


def compute_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_classes: int,
    loss_type: str = "cross_entropy",
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
) -> jnp.ndarray:
    """Unified loss dispatcher supporting cross-entropy and weighted focal loss."""
    if loss_type in ("focal", "weighted_focal"):
        return weighted_focal_loss(logits, labels, alpha=alpha, gamma=gamma)
    return cross_entropy_loss(logits, labels, num_classes)


def compute_accuracy(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Compute classification accuracy."""
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)


def preprocess_model_input(
    x: jnp.ndarray,
    target_dtype: jnp.dtype = jnp.bfloat16,
    mean: jnp.ndarray | None = None,
    std: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Safely cast integer/uint8 inputs to target_dtype and normalize on-GPU."""
    if jnp.issubdtype(x.dtype, jnp.integer):
        x = x.astype(target_dtype) / 255.0
        if mean is not None:
            x = x - mean.astype(target_dtype)
        if std is not None:
            x = x / std.astype(target_dtype)
    elif jnp.issubdtype(x.dtype, jnp.floating) and x.dtype != target_dtype:
        x = x.astype(target_dtype)
    return x


def evaluate_model(
    graphdef: nnx.GraphDef,
    params: Any,
    x: jnp.ndarray,
    y: jnp.ndarray,
    num_classes: int,
    groups: np.ndarray | None = None,
    batch_size: int = 256,
    return_groups: bool = False,
    loss_type: str = "cross_entropy",
) -> tuple[float, float] | tuple[float, float, float | None, dict[int, float]]:
    """Evaluate model on dataset (x, y) in minibatches to avoid OOM.

    Args:
        graphdef: Model graph structure.
        params: Model parameters.
        x: Input array (images or embeddings).
        y: Ground truth labels.
        num_classes: Number of classes.
        groups: Optional group array (for worst-group accuracy).
        batch_size: Evaluation batch size.
        return_groups: If True, returns (loss, acc, wga, group_accs).
            If False, returns (loss, acc) for backward compatibility.
        loss_type: Type of loss function ('cross_entropy' or 'focal').
    """
    n_samples = x.shape[0]

    @jax.jit
    def _eval_step(p: Any, xb: jax.Array, yb: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        xb_prep = preprocess_model_input(xb, target_dtype=jnp.float32)
        mod = nnx.merge(graphdef, p)
        logits = mod(xb_prep)
        loss = compute_loss(logits, yb, num_classes, loss_type=loss_type)
        preds = jnp.argmax(logits, axis=-1)
        acc = jnp.mean(preds == yb)
        return loss, acc, preds

    batch_records: list[tuple[jax.Array, jax.Array, int]] = []
    all_preds = []

    for i in range(0, n_samples, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        loss, acc, preds = _eval_step(params, xb, yb)
        batch_records.append((loss, acc, len(xb)))
        if groups is not None:
            all_preds.append(np.asarray(preds))

    total_loss = sum(float(b_loss) * count for b_loss, b_acc, count in batch_records)
    total_acc = sum(float(b_acc) * count for b_loss, b_acc, count in batch_records)

    denom = max(n_samples, 1)
    avg_loss = total_loss / denom
    avg_acc = total_acc / denom

    if not return_groups:
        return avg_loss, avg_acc

    wga = None
    group_accs = {}
    if groups is not None and len(all_preds) > 0:
        flat_preds = np.concatenate(all_preds, axis=0)
        y_np = np.asarray(y)
        groups_np = np.asarray(groups)
        unique_groups = np.unique(groups_np)
        for g in unique_groups:
            mask = groups_np == g
            if np.sum(mask) > 0:
                group_accs[int(g)] = float(np.mean(flat_preds[mask] == y_np[mask]))
        if len(group_accs) > 0:
            wga = float(min(group_accs.values()))

    return avg_loss, avg_acc, wga, group_accs


class BaseFederatedMethod(ABC):
    """Abstract base class for Federated Domain Generalization methods."""

    def __init__(
        self,
        model: nnx.Module,
        num_clients: int,
        learning_rate: float = 0.01,
        optimizer: optax.GradientTransformation | None = None,
        compute_dtype: jnp.dtype = jnp.bfloat16,
    ):
        self.num_clients = num_clients
        self.learning_rate = learning_rate
        self.compute_dtype = compute_dtype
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
