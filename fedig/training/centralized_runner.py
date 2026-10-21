"""Centralized V-REx training runner in JAX / Flax NNX."""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.loader import H100PrefetchIterator, get_default_accelerator_device
from fedig.logging import WandbLogger
from fedig.methods.base import IMAGENET_MEAN, IMAGENET_STD, evaluate_model
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model


def run_centralized_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
    eval_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute complete centralized V-REx training experiment."""
    rng = jax.random.PRNGKey(config.seed)
    model_rng, _ = jax.random.split(rng)
    device = get_default_accelerator_device()

    # Multi-environment data: each client represents an environment
    train_loader, val_split, test_split = get_federated_data(config)
    val_x, val_y = val_split.to_jax()
    test_x, test_y = test_split.to_jax()
    has_val = len(val_split.x) > 0

    # Detect pre-extracted embeddings (e.g. 2D array of shape [N, 2048])
    is_feature_input = (val_split.x.ndim == 2) if has_val else (test_split.x.ndim == 2)
    if is_feature_input:
        in_channels = val_split.x.shape[-1] if has_val else test_split.x.shape[-1]
        model_name = "mlp"
    else:
        in_channels = config.image_shape[-1]
        model_name = config.model

    compute_dtype = jnp.bfloat16 if getattr(config, "precision", "bfloat16") == "bfloat16" else jnp.float32
    model = create_model(
        model_name=model_name,
        num_classes=config.num_classes,
        in_channels=in_channels,
        is_fedsr=False,
        dtype=compute_dtype,
        param_dtype=jnp.float32,
        rngs=nnx.Rngs(params=int(model_rng[0])),
    )

    if config.optimizer == "sgd":
        opt = optax.sgd(learning_rate=config.learning_rate)
    else:
        opt = optax.adam(learning_rate=config.learning_rate)

    loss_type = getattr(config, "loss_type", "cross_entropy")
    normalize_mean, normalize_std = None, None
    if getattr(config, "normalize_imagenet", False) and (
        config.dataset in ("pacs", "vlcs", "fed_isic2019", "camelyon17")
        or config.model in ("resnet18", "efficientnet_b0")
    ):
        normalize_mean = IMAGENET_MEAN
        normalize_std = IMAGENET_STD

    vrex = CentralizedVReX(
        model=model,
        num_classes=config.num_classes,
        num_envs=getattr(train_loader, "num_clients", config.num_clients),
        learning_rate=config.learning_rate,
        variance_weight=config.variance_weight,
        optimizer=opt,
        compute_dtype=compute_dtype,
        loss_type=loss_type,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
    )

    params = vrex.params
    opt_state = vrex.opt_state
    step_jit = jax.jit(vrex.train_step, donate_argnums=(0, 1))

    best_val_acc = -1.0
    best_val_wga = -1.0
    best_val_loss = float("inf")
    best_val_loss_ema = float("inf")
    val_loss_ema: float | None = None
    test_acc_at_best_val = -1.0
    test_wga_at_best_val = -1.0
    test_loss_at_best_val = float("inf")
    final_val_acc = -1.0
    final_val_wga = -1.0
    final_val_loss = float("inf")
    final_val_loss_ema = float("inf")
    final_test_acc = -1.0
    final_test_wga = -1.0
    final_test_loss = float("inf")
    best_epoch = -1

    epochs = config.epochs or config.rounds
    prefetch_buffer = max(1, getattr(config, "data_prefetch", 2))
    if not isinstance(train_loader, H100PrefetchIterator):
        train_iter = H100PrefetchIterator(train_loader, buffer_size=prefetch_buffer, device=device)
    else:
        train_iter = train_loader

    try:
        for ep in range(1, epochs + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = H100PrefetchIterator(train_loader, buffer_size=prefetch_buffer, device=device)
                batch = next(train_iter)

            bx = batch["x"] if isinstance(batch, dict) else batch.x
            by = batch["y"] if isinstance(batch, dict) else batch.y
            params, opt_state, step_metrics = step_jit(params, opt_state, bx, by)

            log_payload = {f"VReX/Train/{k}": v for k, v in step_metrics.items()}
            log_payload["epoch"] = ep
            log_payload["train/loss"] = step_metrics["loss_vrex"]
            if "loss_mean" in step_metrics:
                log_payload["train/loss_mean"] = step_metrics["loss_mean"]
            if "loss_variance" in step_metrics:
                log_payload["train/loss_variance"] = step_metrics["loss_variance"]

            is_eval_epoch = (ep % config.eval_every == 0) or (ep == epochs)
            if is_eval_epoch:
                test_loss, test_acc, test_wga, test_group_accs = evaluate_model(
                    vrex.graphdef,
                    params,
                    test_x,
                    test_y,
                    config.num_classes,
                    groups=test_split.groups,
                    batch_size=config.eval_batch_size,
                    return_groups=True,
                    loss_type=loss_type,
                    normalize_mean=normalize_mean,
                    normalize_std=normalize_std,
                )
                if has_val:
                    val_loss, val_acc, val_wga, val_group_accs = evaluate_model(
                        vrex.graphdef,
                        params,
                        val_x,
                        val_y,
                        config.num_classes,
                        groups=val_split.groups,
                        batch_size=config.eval_batch_size,
                        return_groups=True,
                        loss_type=loss_type,
                        normalize_mean=normalize_mean,
                        normalize_std=normalize_std,
                    )
                else:
                    val_loss, val_acc, val_wga, val_group_accs = test_loss, test_acc, test_wga, test_group_accs

                if val_loss_ema is None:
                    val_loss_ema = float(val_loss)
                else:
                    alpha = getattr(config, "val_loss_ema_alpha", 0.2)
                    val_loss_ema = alpha * float(val_loss) + (1.0 - alpha) * val_loss_ema

                final_val_acc = val_acc
                final_val_wga = val_wga if val_wga is not None else -1.0
                final_val_loss = float(val_loss)
                final_val_loss_ema = val_loss_ema
                final_test_acc = test_acc
                final_test_wga = test_wga if test_wga is not None else -1.0
                final_test_loss = test_loss

                selection_metric = getattr(config, "model_selection_metric", "val_acc")
                if selection_metric == "val_loss_ema":
                    is_better = val_loss_ema < best_val_loss_ema
                elif selection_metric == "val_loss":
                    is_better = float(val_loss) < best_val_loss
                elif selection_metric == "val_wga":
                    is_better = (val_wga > best_val_wga) if val_wga is not None else (val_acc > best_val_acc)
                else:
                    # Model selection: use validation WGA when groups exist (following Sagawa et al.); otherwise overall val acc
                    if val_wga is not None:
                        is_better = val_wga > best_val_wga
                    else:
                        is_better = val_acc > best_val_acc

                if is_better:
                    best_val_acc = val_acc
                    best_val_wga = val_wga if val_wga is not None else -1.0
                    best_val_loss = float(val_loss)
                    best_val_loss_ema = val_loss_ema
                    test_acc_at_best_val = test_acc
                    test_wga_at_best_val = test_wga if test_wga is not None else -1.0
                    test_loss_at_best_val = test_loss
                    best_epoch = ep

                log_payload["VReX/Val/Loss"] = val_loss
                log_payload["VReX/Val/LossEMA"] = val_loss_ema
                log_payload["VReX/Val/Accuracy"] = val_acc
                log_payload["VReX/Val/BestAccuracy"] = best_val_acc
                log_payload["VReX/Val/BestLossEMA"] = best_val_loss_ema
                log_payload["VReX/Test/Loss"] = test_loss
                log_payload["VReX/Test/Accuracy"] = test_acc
                log_payload["VReX/Test/AccuracyAtBestVal"] = test_acc_at_best_val
                log_payload["val/loss_ema"] = val_loss_ema
                log_payload["val_loss_ema"] = val_loss_ema
                log_payload["val/best_loss_ema"] = best_val_loss_ema

                # Group metrics logging
                if val_wga is not None:
                    log_payload["VReX/Val/WGA"] = val_wga
                    log_payload["val/wga"] = val_wga
                    log_payload["val/best_wga"] = best_val_wga
                if test_wga is not None:
                    log_payload["VReX/Test/WGA"] = test_wga
                    log_payload["test/wga"] = test_wga
                    log_payload["test/wga_at_best_val"] = test_wga_at_best_val
                for g_id, g_acc in val_group_accs.items():
                    log_payload[f"val/group_{g_id}_acc"] = g_acc
                for g_id, g_acc in test_group_accs.items():
                    log_payload[f"test/group_{g_id}_acc"] = g_acc

                # Generic / standardized evaluation metrics across all algorithms
                log_payload["test/loss"] = test_loss
                log_payload["test/acc"] = test_acc
                log_payload["test/test_acc_at_best_val"] = test_acc_at_best_val
                log_payload["val_acc"] = val_acc
                log_payload["val_loss"] = val_loss
                log_payload["accuracy"] = test_acc
                log_payload["loss"] = test_loss

                if eval_callback is not None:
                    eval_metrics = {
                        "epoch": ep,
                        "round": ep,
                        "val_loss": val_loss,
                        "val_loss_ema": val_loss_ema,
                        "val_acc": val_acc,
                        "val_wga": val_wga,
                        "best_val_loss_ema": best_val_loss_ema,
                        "best_epoch": best_epoch,
                        "is_better": is_better,
                    }
                    eval_callback(ep, eval_metrics)

                # Periodic progress output to console
                train_loss_val = step_metrics.get("loss_mean", step_metrics.get("loss_vrex", float("nan")))
                print(
                    f"[vrex] Epoch {ep:3d}/{config.epochs:3d} | "
                    f"Train Loss: {float(train_loss_val):.4f} | "
                    f"Val Loss: {float(val_loss):.4f} | "
                    f"Val Acc: {val_acc * 100:.2f}% | "
                    f"Best Val Acc: {best_val_acc * 100:.2f}%"
                )

            if logger is not None:
                logger.log(log_payload, step=ep)
    finally:
        if hasattr(train_iter, "close"):
            train_iter.close()
        if hasattr(train_loader, "close"):
            train_loader.close()

    results = {
        "best_val_acc": best_val_acc,
        "best_val_wga": best_val_wga if best_val_wga >= 0 else None,
        "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
        "best_val_loss_ema": best_val_loss_ema if best_val_loss_ema < float("inf") else None,
        "best_test_acc": test_acc_at_best_val,
        "test_acc": test_acc_at_best_val,
        "test_wga": test_wga_at_best_val if test_wga_at_best_val >= 0 else None,
        "test_loss": test_loss_at_best_val,
        "final_val_acc": final_val_acc,
        "final_val_wga": final_val_wga if final_val_wga >= 0 else None,
        "final_val_loss": final_val_loss if final_val_loss < float("inf") else None,
        "final_val_loss_ema": final_val_loss_ema if final_val_loss_ema < float("inf") else None,
        "final_test_acc": final_test_acc,
        "final_test_wga": final_test_wga if final_test_wga >= 0 else None,
        "final_test_loss": final_test_loss,
        "best_epoch": best_epoch,
        "epochs": epochs,
    }

    if logger is not None:
        summary_dict = {
            "best_val_acc": best_val_acc,
            "final_val_acc": final_val_acc,
            "final_test_acc": final_test_acc,
            "final_test_loss": final_test_loss,
            "best_epoch": best_epoch,
            "val_acc": best_val_acc,
            "test_acc": test_acc_at_best_val,
            "test_loss": test_loss_at_best_val,
            "accuracy": test_acc_at_best_val,
            "loss": test_loss_at_best_val,
            "VReX/best_val_acc": best_val_acc,
            "VReX/test_acc_at_best_val": test_acc_at_best_val,
            "VReX/final_test_loss": final_test_loss,
        }
        if best_val_loss_ema < float("inf"):
            summary_dict["best_val_loss_ema"] = best_val_loss_ema
            summary_dict["final_val_loss_ema"] = final_val_loss_ema
            summary_dict["val_loss_ema"] = best_val_loss_ema
            summary_dict["VReX/best_val_loss_ema"] = best_val_loss_ema
        if best_val_wga >= 0:
            summary_dict["best_val_wga"] = best_val_wga
            summary_dict["test_wga_at_best_val"] = test_wga_at_best_val
            summary_dict["VReX/best_val_wga"] = best_val_wga
            summary_dict["VReX/test_wga_at_best_val"] = test_wga_at_best_val
        logger.log_summary(summary_dict)

    return results
