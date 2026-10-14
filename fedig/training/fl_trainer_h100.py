"""Vectorized H100 GPU training step with JIT buffer donation, vmap chunking, and scan."""

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax


def cross_entropy_loss(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Standard numerically stable cross-entropy loss."""
    return optax.softmax_cross_entropy_with_integer_labels(logits=logits, labels=labels).mean()


def accuracy_metric(logits: jnp.ndarray, labels: jnp.ndarray) -> jnp.ndarray:
    """Top-1 classification accuracy."""
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == labels)


def create_h100_train_step(
    forward_fn: Callable[[Any, jnp.ndarray], jnp.ndarray],
    client_optimizer: optax.GradientTransformation,
    server_optimizer: optax.GradientTransformation,
    local_steps: int,
    vmap_chunk_size: int | None = None,
    compute_dtype: jnp.dtype = jnp.bfloat16,
    normalize_mean: jnp.ndarray | None = None,
    normalize_std: jnp.ndarray | None = None,
    augment: bool = False,
) -> Callable[..., tuple[Any, Any, dict[str, Any]]]:
    """Build a production-grade H100 federated training step.

    Features:
      1. @partial(jax.jit, donate_argnums=(0, 1)) to reuse HBM3 buffers in-place.
      2. lax.scan over local steps K with on-GPU uint8 -> bfloat16 casting & augmentations.
      3. Vectorized execution across clients via jax.vmap or jax.lax.map with vmap_chunk_size.
      4. Weighted server parameter aggregation and optimizer update.

    Args:
        forward_fn: Callable (params, x) -> logits.
        client_optimizer: Optax optimizer for local client steps.
        server_optimizer: Optax optimizer for server aggregation update.
        local_steps: Number of local gradient steps K per round.
        vmap_chunk_size: If specified, chunk client execution with jax.lax.map(..., batch_size=...).
        compute_dtype: Floating point precision for forward pass (default jnp.bfloat16).
        normalize_mean: Optional channel means for normalization.
        normalize_std: Optional channel stds for normalization.
        augment: If True, applies random horizontal flips on-GPU inside scan.

    Returns:
        JIT-compiled training step function:
        step(server_params, server_opt_state, batch, rng) -> (new_params, new_opt_state, metrics)
    """

    def single_client_step(
        server_params: Any,
        client_x: jnp.ndarray,  # Shape: (K, B, *feat_dims) or (B, *feat_dims) if K=1
        client_y: jnp.ndarray,  # Shape: (K, B) or (B,) if K=1
        client_rng: jax.Array,
    ) -> tuple[Any, dict[str, Any]]:
        # Ensure 3D input (K, B, ...)
        x_seq = client_x if client_x.ndim >= 3 and local_steps > 1 else jnp.expand_dims(client_x, 0)
        y_seq = client_y if client_y.ndim >= 2 and local_steps > 1 else jnp.expand_dims(client_y, 0)

        initial_client_opt_state = client_optimizer.init(server_params)

        def scan_body(carry: tuple[Any, Any], step_input: tuple[int, jnp.ndarray, jnp.ndarray]):
            params, opt_state = carry
            step_idx, x_b, y_b = step_input
            step_rng = jax.random.fold_in(client_rng, step_idx)

            # 1. On-GPU uint8 -> compute_dtype casting & normalization
            x_fp = x_b.astype(compute_dtype)
            if jnp.issubdtype(x_b.dtype, jnp.integer) or jnp.max(x_fp) > 1.0:
                x_fp = x_fp / 255.0

            if normalize_mean is not None:
                x_fp = x_fp - normalize_mean.astype(compute_dtype)
            if normalize_std is not None:
                x_fp = x_fp / normalize_std.astype(compute_dtype)

            # 2. PRNG-based GPU augmentation (e.g. random horizontal flip for 4D images)
            if augment and x_fp.ndim == 4:
                flip_rng, _ = jax.random.split(step_rng)
                do_flip = jax.random.bernoulli(flip_rng, p=0.5, shape=(x_fp.shape[0], 1, 1, 1))
                x_fp = jnp.where(do_flip, jnp.flip(x_fp, axis=2), x_fp)

            # 3. Forward pass & loss
            def loss_fn(p: Any) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
                logits = forward_fn(p, x_fp)
                loss = cross_entropy_loss(logits, y_b)
                acc = accuracy_metric(logits, y_b)
                return loss, (loss, acc)

            (loss_val, (l_out, acc_out)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)

            # 4. Client optimizer update
            updates, next_opt_state = client_optimizer.update(grads, opt_state, params)
            next_params = optax.apply_updates(params, updates)

            metrics = {"loss": l_out, "accuracy": acc_out}
            return (next_params, next_opt_state), metrics

        step_indices = jnp.arange(local_steps, dtype=jnp.int32)
        (final_params, _), step_metrics = jax.lax.scan(
            scan_body,
            (server_params, initial_client_opt_state),
            (step_indices, x_seq, y_seq),
        )

        # Compute parameter update delta: Delta_c = final_params - server_params
        delta = jax.tree_util.tree_map(lambda p_final, p_init: p_final - p_init, final_params, server_params)
        client_metrics = {
            "loss": jnp.mean(step_metrics["loss"]),
            "accuracy": jnp.mean(step_metrics["accuracy"]),
        }
        return delta, client_metrics

    def cohort_step(
        server_params: Any,
        cohort_x: jnp.ndarray,
        cohort_y: jnp.ndarray,
        cohort_rngs: jax.Array,
    ) -> tuple[Any, dict[str, Any]]:
        if vmap_chunk_size is None:
            # Full vmap across all C clients simultaneously
            return jax.vmap(single_client_step, in_axes=(None, 0, 0, 0))(server_params, cohort_x, cohort_y, cohort_rngs)
        else:
            # Micro-batched vmap chunks executed sequentially via jax.lax.map
            client_inputs = (cohort_x, cohort_y, cohort_rngs)

            def chunk_client_fn(c_in: tuple[jnp.ndarray, jnp.ndarray, jax.Array]):
                x_c, y_c, rng_c = c_in
                return single_client_step(server_params, x_c, y_c, rng_c)

            return jax.lax.map(chunk_client_fn, client_inputs, batch_size=vmap_chunk_size)

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_round_step(
        server_params: Any,
        server_opt_state: Any,
        batch: dict[str, Any],
        rng: jax.Array,
    ) -> tuple[Any, Any, dict[str, Any]]:
        cohort_x = batch["x"]
        cohort_y = batch["y"]
        client_weights = batch.get("client_weights")

        num_clients = cohort_x.shape[0]
        cohort_rngs = jax.random.split(rng, num_clients)

        # 1. Execute all client local updates
        deltas, client_metrics = cohort_step(server_params, cohort_x, cohort_y, cohort_rngs)

        # 2. Weighted aggregation across clients
        if client_weights is not None:
            norm_weights = client_weights / jnp.maximum(jnp.sum(client_weights), 1e-8)
        else:
            norm_weights = jnp.ones((num_clients,), dtype=jnp.float32) / num_clients

        def _aggregate(d: jnp.ndarray) -> jnp.ndarray:
            # d has shape (C, ...)
            return jnp.tensordot(norm_weights, d, axes=(0, 0))

        avg_delta = jax.tree_util.tree_map(_aggregate, deltas)

        # 3. Server optimizer update: in standard FL pseudo-gradient is -avg_delta
        pseudo_grads = jax.tree_util.tree_map(lambda d: -d, avg_delta)
        server_updates, next_server_opt_state = server_optimizer.update(pseudo_grads, server_opt_state, server_params)
        new_server_params = optax.apply_updates(server_params, server_updates)

        norm_fn = optax.tree.norm if hasattr(optax, "tree") and hasattr(optax.tree, "norm") else optax.global_norm
        round_metrics = {
            "loss": jnp.mean(client_metrics["loss"]),
            "accuracy": jnp.mean(client_metrics["accuracy"]),
            "delta_norm": norm_fn(avg_delta),
        }
        return new_server_params, next_server_opt_state, round_metrics

    return train_round_step
