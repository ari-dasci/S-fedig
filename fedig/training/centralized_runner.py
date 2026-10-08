"""Centralized V-REx training runner in JAX / Flax NNX."""

from typing import Any

import jax
import optax
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.logging import WandbLogger
from fedig.methods.base import evaluate_model
from fedig.methods.vrex import CentralizedVReX
from fedig.models import create_model


def run_centralized_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
) -> dict[str, Any]:
    """Execute complete centralized V-REx training experiment."""
    rng = jax.random.PRNGKey(config.seed)
    model_rng, _ = jax.random.split(rng)

    # Multi-environment data: each client represents an environment
    train_loader, val_split, test_split = get_federated_data(config)
    val_x, val_y = val_split.to_jax()
    test_x, test_y = test_split.to_jax()
    has_val = len(val_split.x) > 0

    in_channels = config.image_shape[-1]
    model = create_model(
        model_name=config.model,
        num_classes=config.num_classes,
        in_channels=in_channels,
        is_fedsr=False,
        rngs=nnx.Rngs(params=int(model_rng[0])),
    )

    if config.optimizer == "sgd":
        opt = optax.sgd(learning_rate=config.learning_rate)
    else:
        opt = optax.adam(learning_rate=config.learning_rate)

    vrex = CentralizedVReX(
        model=model,
        num_classes=config.num_classes,
        num_envs=train_loader.num_clients,
        learning_rate=config.learning_rate,
        variance_weight=config.variance_weight,
        optimizer=opt,
    )

    params = vrex.params
    opt_state = vrex.opt_state
    step_jit = jax.jit(vrex.train_step)

    best_val_acc = -1.0
    test_acc_at_best_val = -1.0
    test_loss_at_best_val = float("inf")
    final_val_acc = -1.0
    final_test_acc = -1.0
    final_test_loss = float("inf")
    best_epoch = -1

    epochs = config.epochs or config.rounds
    for ep in range(1, epochs + 1):
        batch = train_loader.sample_batch()
        params, opt_state, step_metrics = step_jit(params, opt_state, batch.x, batch.y)

        log_payload = {f"VReX/Train/{k}": v for k, v in step_metrics.items()}
        log_payload["epoch"] = ep
        log_payload["train/loss"] = step_metrics["loss_vrex"]
        if "loss_mean" in step_metrics:
            log_payload["train/loss_mean"] = step_metrics["loss_mean"]
        if "loss_variance" in step_metrics:
            log_payload["train/loss_variance"] = step_metrics["loss_variance"]

        is_eval_epoch = (ep % config.eval_every == 0) or (ep == epochs)
        if is_eval_epoch:
            test_loss, test_acc = evaluate_model(
                vrex.graphdef,
                params,
                test_x,
                test_y,
                config.num_classes,
                batch_size=config.eval_batch_size,
            )
            if has_val:
                val_loss, val_acc = evaluate_model(
                    vrex.graphdef,
                    params,
                    val_x,
                    val_y,
                    config.num_classes,
                    batch_size=config.eval_batch_size,
                )
            else:
                val_loss, val_acc = test_loss, test_acc
            final_val_acc = val_acc
            final_test_acc = test_acc
            final_test_loss = test_loss
            # Epoch selection uses validation accuracy only; test accuracy is recorded alongside.
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                test_acc_at_best_val = test_acc
                test_loss_at_best_val = test_loss
                best_epoch = ep

            log_payload["VReX/Val/Loss"] = val_loss
            log_payload["VReX/Val/Accuracy"] = val_acc
            log_payload["VReX/Val/BestAccuracy"] = best_val_acc
            log_payload["VReX/Test/Loss"] = test_loss
            log_payload["VReX/Test/Accuracy"] = test_acc
            log_payload["VReX/Test/AccuracyAtBestVal"] = test_acc_at_best_val

            # Generic / standardized evaluation metrics across all algorithms
            log_payload["test/loss"] = test_loss
            log_payload["test/acc"] = test_acc
            log_payload["test/test_acc_at_best_val"] = test_acc_at_best_val
            log_payload["val_acc"] = val_acc
            log_payload["val_loss"] = val_loss
            log_payload["accuracy"] = test_acc
            log_payload["loss"] = test_loss

        if logger is not None:
            logger.log(log_payload, step=ep)

    results = {
        "best_val_acc": best_val_acc,
        "best_test_acc": test_acc_at_best_val,
        "test_acc": test_acc_at_best_val,
        "test_loss": test_loss_at_best_val,
        "final_val_acc": final_val_acc,
        "final_test_acc": final_test_acc,
        "final_test_loss": final_test_loss,
        "best_epoch": best_epoch,
        "epochs": epochs,
    }

    if logger is not None:
        logger.log_summary(
            {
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
        )

    return results
