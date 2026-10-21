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

IMAGENET_MEAN = jnp.array([0.485, 0.456, 0.406], dtype=jnp.float32)
IMAGENET_STD = jnp.array([0.229, 0.224, 0.225], dtype=jnp.float32)


def cross_entropy_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_classes: int,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Standard multi-class cross-entropy loss."""
    one_hot = jax.nn.one_hot(labels, num_classes)
    log_probs = jax.nn.log_softmax(logits)
    sample_losses = -jnp.sum(one_hot * log_probs, axis=-1)
    if reduction == "none":
        return sample_losses
    return jnp.mean(sample_losses)


def weighted_focal_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Weighted Focal Loss as formulated in FLamby for ISIC-2019."""
    if alpha is None:
        alpha = ISIC2019_FLAMBY_ALPHA
    one_hot = jax.nn.one_hot(labels, logits.shape[-1], dtype=logits.dtype)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    logpt = jnp.sum(log_probs * one_hot, axis=-1)
    pt = jnp.exp(logpt)
    at = alpha[labels]
    sample_losses = -at * ((1.0 - pt) ** gamma) * logpt
    if reduction == "none":
        return sample_losses
    return jnp.mean(sample_losses)


def compute_loss(
    logits: jnp.ndarray,
    labels: jnp.ndarray,
    num_classes: int,
    loss_type: str = "cross_entropy",
    alpha: jnp.ndarray | None = None,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> jnp.ndarray:
    """Unified loss dispatcher supporting cross-entropy and weighted focal loss."""
    if loss_type in ("focal", "weighted_focal"):
        return weighted_focal_loss(logits, labels, alpha=alpha, gamma=gamma, reduction=reduction)
    return cross_entropy_loss(logits, labels, num_classes, reduction=reduction)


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
    elif jnp.issubdtype(x.dtype, jnp.floating):
        if x.dtype != target_dtype:
            x = x.astype(target_dtype)
        if mean is not None:
            x = x - mean.astype(target_dtype)
        if std is not None:
            x = x / std.astype(target_dtype)
    return x


_EVAL_STEP_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_eval_step(
    graphdef: nnx.GraphDef,
    num_classes: int,
    loss_type: str,
    mean_tuple: tuple[float, ...] | None = None,
    std_tuple: tuple[float, ...] | None = None,
) -> Any:
    key = (id(graphdef), num_classes, loss_type, mean_tuple, std_tuple)
    step_fn = _EVAL_STEP_CACHE.get(key)
    if step_fn is None:
        mean_arr = jnp.array(mean_tuple, dtype=jnp.float32) if mean_tuple is not None else None
        std_arr = jnp.array(std_tuple, dtype=jnp.float32) if std_tuple is not None else None

        @jax.jit
        def _step(
            p: Any,
            xb: jax.Array,
            yb: jax.Array,
            mask: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            xb_prep = preprocess_model_input(xb, target_dtype=jnp.float32, mean=mean_arr, std=std_arr)
            mod = nnx.merge(graphdef, p)
            logits = mod(xb_prep)
            per_sample_loss = compute_loss(logits, yb, num_classes, loss_type=loss_type, reduction="none")
            valid_loss = jnp.sum(per_sample_loss * mask)
            preds = jnp.argmax(logits, axis=-1)
            valid_acc = jnp.sum((preds == yb).astype(jnp.float32) * mask)
            return valid_loss, valid_acc, preds

        step_fn = _step
        _EVAL_STEP_CACHE[key] = step_fn
    return step_fn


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
    normalize_mean: jnp.ndarray | None = None,
    normalize_std: jnp.ndarray | None = None,
) -> tuple[float, float] | tuple[float, float, float | None, dict[int, float]]:
    """Evaluate model on dataset (x, y) with static batch padding to eliminate dynamic-shape recompilations.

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
        normalize_mean: Optional channel means for normalization.
        normalize_std: Optional channel stds for normalization.
    """
    n_samples = int(x.shape[0])
    if n_samples == 0:
        if not return_groups:
            return 0.0, 0.0
        return 0.0, 0.0, None, {}

    mean_tup = tuple(float(v) for v in np.asarray(normalize_mean).flatten()) if normalize_mean is not None else None
    std_tup = tuple(float(v) for v in np.asarray(normalize_std).flatten()) if normalize_std is not None else None
    eval_step = _get_eval_step(graphdef, num_classes, loss_type, mean_tuple=mean_tup, std_tuple=std_tup)

    total_loss = 0.0
    total_acc = 0.0
    total_valid = 0
    all_preds: list[np.ndarray] = []

    eval_bs = max(1, int(batch_size))

    for i in range(0, n_samples, eval_bs):
        xb = x[i : i + eval_bs]
        yb = y[i : i + eval_bs]
        actual_len = int(xb.shape[0])

        pad_len = eval_bs - actual_len
        if pad_len > 0:
            if isinstance(xb, np.ndarray):
                xb_padded = np.pad(xb, [(0, pad_len)] + [(0, 0)] * (xb.ndim - 1), mode="constant")
                yb_padded = np.pad(yb, [(0, pad_len)] + [(0, 0)] * (yb.ndim - 1), mode="constant")
            else:
                xb_padded = jnp.pad(xb, [(0, pad_len)] + [(0, 0)] * (xb.ndim - 1), mode="constant")
                yb_padded = jnp.pad(yb, [(0, pad_len)] + [(0, 0)] * (yb.ndim - 1), mode="constant")
            mask = np.ones((eval_bs,), dtype=np.float32)
            mask[actual_len:] = 0.0
        else:
            xb_padded = xb
            yb_padded = yb
            mask = np.ones((eval_bs,), dtype=np.float32)

        mask_jax = jnp.asarray(mask, dtype=jnp.float32)
        b_loss, b_acc, preds = eval_step(params, xb_padded, yb_padded, mask_jax)

        total_loss += float(b_loss)
        total_acc += float(b_acc)
        total_valid += actual_len

        if groups is not None:
            real_preds = np.asarray(preds)[:actual_len]
            all_preds.append(real_preds)

    denom = max(total_valid, 1)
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
        normalize_mean: jnp.ndarray | None = None,
        normalize_std: jnp.ndarray | None = None,
    ):
        self.num_clients = num_clients
        self.learning_rate = learning_rate
        self.compute_dtype = compute_dtype
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std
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
