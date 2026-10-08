"""Synchronized federated training runner in JAX / Flax NNX."""

from typing import Any

import jax
import optax
from flax import nnx

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.logging import WandbLogger
from fedig.methods.base import evaluate_model
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.models import create_model


def run_federated_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
) -> dict[str, Any]:
    """Execute complete federated training experiment according to ExperimentConfig.

    Args:
        config: Experiment configuration dataclass.
        logger: Optional initialized WandbLogger instance.

    Returns:
        Dictionary containing best and final test accuracies and losses.
    """
    # 1. Device and RNG initialization
    rng = jax.random.PRNGKey(config.seed)
    model_rng, round_rng = jax.random.split(rng)

    # 2. Data loading
    train_loader, test_split = get_federated_data(config)
    test_x, test_y = test_split.to_jax()

    # 3. Model construction
    is_fedsr = config.method == "fedsr"
    in_channels = config.image_shape[-1]
    model = create_model(
        model_name=config.model,
        num_classes=config.num_classes,
        in_channels=in_channels,
        is_fedsr=is_fedsr,
        z_dim=config.z_dim,
        rngs=nnx.Rngs(params=int(model_rng[0])),
    )

    # 4. Optimizer setup
    if config.optimizer == "sgd":
        opt = optax.sgd(learning_rate=config.learning_rate)
    else:
        opt = optax.adam(learning_rate=config.learning_rate)

    # 5. Method instantiation
    num_clients = train_loader.num_clients
    if config.method == "fedig":
        method = FedIG(
            model=model,
            num_clients=num_clients,
            num_classes=config.num_classes,
            learning_rate=config.learning_rate,
            mu=config.mu,
            lambda_min=config.lambda_min,
            beta=config.beta,
            weight_decay=config.weight_decay,
            use_projection=config.use_projection,
            optimizer=opt,
        )
    elif config.method == "fedavg":
        method = FedAvg(
            model=model,
            num_clients=num_clients,
            num_classes=config.num_classes,
            learning_rate=config.learning_rate,
            optimizer=opt,
        )
    elif config.method == "fedsr":
        method = FedSR(
            model=model,  # type: ignore
            num_clients=num_clients,
            num_classes=config.num_classes,
            z_dim=config.z_dim,
            l2r_coeff=config.l2r_coeff,
            cmi_coeff=config.cmi_coeff,
            stats_momentum=config.stats_momentum,
            learning_rate=config.learning_rate,
            optimizer=opt,
        )
    elif config.method == "fediir":
        method = FedIIR(
            model=model,
            num_clients=num_clients,
            num_classes=config.num_classes,
            gamma=config.gamma,
            learning_rate=config.learning_rate,
            optimizer=opt,
        )
    else:
        raise ValueError(f"Unknown federated method: {config.method}")

    # 6. State initialization and JIT compilation
    params = method.params
    opt_state = method.opt_state
    method_state = method.init_method_state()
    step_round_jit = jax.jit(method.step_round)

    best_test_acc = -1.0
    final_test_acc = -1.0
    final_test_loss = float("inf")
    best_round = -1

    # 7. Federated Communication Rounds
    for r in range(1, config.rounds + 1):
        round_rng, step_rng = jax.random.split(round_rng)
        batch = train_loader.sample_batch()

        params, opt_state, method_state, round_metrics = step_round_jit(
            params, opt_state, method_state, batch.x, batch.y, step_rng
        )

        # Logging train round metrics
        log_payload = {f"{config.method}/Train/{k}": v for k, v in round_metrics.items()}
        log_payload["round"] = r

        is_eval_round = (r % config.eval_every == 0) or (r == config.rounds)
        if is_eval_round:
            test_loss, test_acc = evaluate_model(
                method.graphdef,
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
                best_round = r

            log_payload[f"{config.method}/Test/Loss"] = test_loss
            log_payload[f"{config.method}/Test/Accuracy"] = test_acc
            log_payload[f"{config.method}/Test/BestAccuracy"] = best_test_acc

        if logger is not None:
            logger.log(log_payload, step=r)

    return {
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
        "final_test_loss": final_test_loss,
        "best_round": best_round,
        "rounds": config.rounds,
    }
