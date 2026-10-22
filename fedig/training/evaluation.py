"""Device-resident evaluation with one host sync per split."""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from fedig.methods.base import compute_loss, preprocess_model_input


@dataclass
class EvalResult:
    loss: float
    acc: float
    wga: float | None  # worst-group accuracy (None when the split has no groups)
    group_accs: dict[int, float]
    bal_acc: float = 0.0  # balanced accuracy: mean per-class recall over the classes present in the split


@dataclass
class EvalSet:
    """Evaluation split prepared once for repeated evaluation.

    In-memory splits are uploaded to the device once in their storage dtype (uint8 images stay uint8):
    ``full_x`` holds the ``n // batch_size`` full batches as a ``(num_batches, batch_size, ...)`` view
    and ``tail_x`` the zero-padded remainder batch, so no padded copy of the whole split is made.
    Lazy (out-of-core) splits are streamed batch by batch from ``host_x``.
    """

    n: int
    batch_size: int
    y: np.ndarray
    groups: np.ndarray | None = None
    full_x: jax.Array | None = None
    full_y: jax.Array | None = None
    tail_x: jax.Array | None = None
    tail_y: jax.Array | None = None
    tail_mask: jax.Array | None = None
    host_x: Any = None


def _pad_batch(x: np.ndarray, batch_size: int) -> np.ndarray:
    pad = batch_size - x.shape[0]
    return np.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1)) if pad > 0 else x


def prepare_eval_set(x: Any, y: np.ndarray, groups: np.ndarray | None, batch_size: int, device: Any = None) -> EvalSet:
    """Build an :class:`EvalSet` from split arrays (``x`` may be a lazy array exposing slicing)."""
    y = np.asarray(y, dtype=np.int32)
    n = int(y.shape[0])
    bs = max(1, int(batch_size))
    es = EvalSet(n=n, batch_size=bs, y=y, groups=None if groups is None else np.asarray(groups))
    if n == 0:
        return es
    if not isinstance(x, (np.ndarray, jax.Array)):
        es.host_x = x
        return es

    put = functools.partial(jax.device_put, device=device)
    x = np.asarray(x)
    n_full = (n // bs) * bs
    if n_full:
        es.full_x = put(x[:n_full].reshape(n_full // bs, bs, *x.shape[1:]))
        es.full_y = put(y[:n_full].reshape(n_full // bs, bs))
    if n_full < n:
        es.tail_x = put(_pad_batch(x[n_full:], bs)[None])
        es.tail_y = put(_pad_batch(y[n_full:], bs)[None])
        es.tail_mask = put(_pad_batch(np.ones(n - n_full, np.float32), bs)[None])
    return es


@functools.lru_cache(maxsize=None)
def _eval_kernel(
    graphdef: nnx.GraphDef,
    num_classes: int,
    loss_type: str,
    compute_dtype: Any,
    mean: tuple[float, ...] | None,
    std: tuple[float, ...] | None,
    eval_transform: Callable[[jax.Array], jax.Array] | None,
) -> Any:
    mean_arr = None if mean is None else jnp.asarray(mean, jnp.float32)
    std_arr = None if std is None else jnp.asarray(std, jnp.float32)

    @jax.jit
    def run(params: Any, model_state: Any, xs: jax.Array, ys: jax.Array, masks: jax.Array | None):
        model = nnx.merge(graphdef, params, model_state)

        def one_batch(batch):
            xb, yb, mb = batch
            if eval_transform is not None:
                xb = eval_transform(xb)
            logits = model(preprocess_model_input(xb, compute_dtype, mean_arr, std_arr))
            losses = compute_loss(logits, yb, num_classes, loss_type=loss_type, reduction="none")
            preds = jnp.argmax(logits, axis=-1).astype(jnp.int32)
            return jnp.sum(losses * mb), jnp.sum((preds == yb) * mb), preds

        if masks is None:
            masks = jnp.ones(ys.shape, jnp.float32)
        loss_sums, correct_sums, preds = jax.lax.map(one_batch, (xs, ys, masks))
        return jnp.sum(loss_sums), jnp.sum(correct_sums), preds.reshape(-1)

    return run


def _as_tuple(v: Any) -> tuple[float, ...] | None:
    return None if v is None else tuple(float(t) for t in np.asarray(v).ravel())


def balanced_accuracy(y: np.ndarray, preds: np.ndarray) -> float:
    """Mean recall over the classes present in ``y`` (sklearn ``balanced_accuracy_score``, as FLamby reports)."""
    classes, y_idx = np.unique(y, return_inverse=True)
    recall = np.bincount(y_idx, weights=preds == y, minlength=len(classes)) / np.bincount(y_idx)
    return float(np.mean(recall)) if len(classes) else 0.0


def evaluate(
    eval_graphdef: nnx.GraphDef,
    params: Any,
    model_state: Any,
    eval_set: EvalSet,
    num_classes: int,
    loss_type: str = "cross_entropy",
    compute_dtype: Any = jnp.float32,
    normalize_mean: Any = None,
    normalize_std: Any = None,
    eval_transform: Callable[[jax.Array], jax.Array] | None = None,
) -> EvalResult:
    """Evaluate on a prepared split: one dispatch per in-memory split, one host transfer in total.

    ``eval_transform`` (e.g. the ISIC center crop) runs on-device before preprocessing.
    """
    if eval_set.n == 0:
        return EvalResult(0.0, 0.0, None, {})
    kernel = _eval_kernel(
        eval_graphdef,
        num_classes,
        loss_type,
        compute_dtype,
        _as_tuple(normalize_mean),
        _as_tuple(normalize_std),
        eval_transform,
    )
    parts = []
    if eval_set.host_x is not None:
        bs = eval_set.batch_size
        for i in range(0, eval_set.n, bs):
            xb = np.asarray(eval_set.host_x[i : i + bs])
            nb = xb.shape[0]
            mask = _pad_batch(np.ones(nb, np.float32), bs)[None]
            parts.append(
                kernel(
                    params, model_state, _pad_batch(xb, bs)[None], _pad_batch(eval_set.y[i : i + bs], bs)[None], mask
                )
            )
    else:
        if eval_set.full_x is not None:
            parts.append(kernel(params, model_state, eval_set.full_x, eval_set.full_y, None))
        if eval_set.tail_x is not None:
            parts.append(kernel(params, model_state, eval_set.tail_x, eval_set.tail_y, eval_set.tail_mask))

    host_parts = jax.device_get(parts)
    loss_sum = sum(float(p[0]) for p in host_parts)
    correct = sum(float(p[1]) for p in host_parts)
    preds = np.concatenate([p[2] for p in host_parts])[: eval_set.n]

    group_accs: dict[int, float] = {}
    if eval_set.groups is not None:
        hits = preds == eval_set.y
        for g in np.unique(eval_set.groups):
            group_accs[int(g)] = float(np.mean(hits[eval_set.groups == g]))
    wga = min(group_accs.values()) if group_accs else None
    return EvalResult(
        loss_sum / eval_set.n, correct / eval_set.n, wga, group_accs, balanced_accuracy(eval_set.y, preds)
    )
