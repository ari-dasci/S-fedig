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
    train_loader, test_split = get_federated_data(config)
    test_x, test_y = test_split.to_jax()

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

    best_test_acc = -1.0
    final_test_acc = -1.0
    final_test_loss = float("inf")
    best_epoch = -1

    epochs = config.epochs or config.rounds
    for ep in range(1, epochs + 1):
        batch = train_loader.sample_batch()
        params, opt_state, step_metrics = step_jit(params, opt_state, batch.x, batch.y)

        log_payload = {f"VReX/Train/{k}": v for k, v in step_metrics.items()}
        log_payload["epoch"] = ep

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
            final_test_acc = test_acc
            final_test_loss = test_loss
            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_epoch = ep

            log_payload["VReX/Test/Loss"] = test_loss
            log_payload["VReX/Test/Accuracy"] = test_acc
            log_payload["VReX/Test/BestAccuracy"] = best_test_acc

        if logger is not None:
            logger.log(log_payload, step=ep)

    return {
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
        "final_test_loss": final_test_loss,
        "best_epoch": best_epoch,
        "epochs": epochs,
    }
