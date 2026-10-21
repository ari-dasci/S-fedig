"""Synchronized federated training runner in JAX / Flax NNX."""

import time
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
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR
from fedig.models import create_model


def run_federated_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
    eval_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute complete federated training experiment according to ExperimentConfig.

    Args:
        config: Experiment configuration dataclass.
        logger: Optional initialized WandbLogger instance.

    Returns:
        Dictionary with validation-selected results. ``best_val_acc`` / ``best_round`` are
        chosen on the validation split; ``test_acc`` is the test accuracy at that round
        (test is never used for selection). ``final_*`` are from the last eval round.
    """
    # 1. Device and RNG initialization
    rng = jax.random.PRNGKey(config.seed)
    model_rng, round_rng = jax.random.split(rng)
    device = get_default_accelerator_device()
    dev_str = str(device) if device is not None else "unknown"
    is_gpu = "gpu" in dev_str.lower() or "cuda" in dev_str.lower()
    if not is_gpu:
        print(
            f"[fedig WARNING] JAX is executing on CPU ({dev_str}), NOT on a GPU accelerator! GPU utilization in nvidia-smi will be 0%."
        )
    else:
        print(f"[fedig] Target Accelerator: {dev_str}")

    # 2. Data loading
    train_loader, val_split, test_split = get_federated_data(config)
    val_x, val_y = val_split.to_jax()
    test_x, test_y = test_split.to_jax()
    has_val = len(val_split.x) > 0

    # 3. Model construction
    is_fedsr = config.method == "fedsr"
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
        is_fedsr=is_fedsr,
        z_dim=config.z_dim,
        dtype=compute_dtype,
        param_dtype=jnp.float32,
        pretrained=getattr(config, "pretrained", False),
        rngs=nnx.Rngs(params=int(model_rng[0])),
    )

    # 4. Optimizer setup
    if config.optimizer == "sgd":
        opt = optax.sgd(learning_rate=config.learning_rate)
    else:
        opt = optax.adam(learning_rate=config.learning_rate)

    # 5. Method instantiation
    num_clients = getattr(train_loader, "num_clients", config.num_clients)
    loss_type = getattr(config, "loss_type", "cross_entropy")
    normalize_mean, normalize_std = None, None
    if getattr(config, "normalize_imagenet", False) and (
        config.dataset in ("pacs", "vlcs", "fed_isic2019", "camelyon17")
        or config.model in ("resnet18", "efficientnet_b0")
    ):
        normalize_mean = IMAGENET_MEAN
        normalize_std = IMAGENET_STD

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
            compute_dtype=compute_dtype,
            loss_type=loss_type,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
    elif config.method == "fedavg":
        method = FedAvg(
            model=model,
            num_clients=num_clients,
            num_classes=config.num_classes,
            learning_rate=config.learning_rate,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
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
            compute_dtype=compute_dtype,
            loss_type=loss_type,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
    elif config.method == "fediir":
        method = FedIIR(
            model=model,
            num_clients=num_clients,
            num_classes=config.num_classes,
            gamma=config.gamma,
            learning_rate=config.learning_rate,
            optimizer=opt,
            compute_dtype=compute_dtype,
            loss_type=loss_type,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
    else:
        raise ValueError(f"Unknown federated method: {config.method}")

    # 6. State initialization and JIT compilation with buffer donation
    params = method.params
    opt_state = method.opt_state
    method_state = method.init_method_state()
    step_round_jit = jax.jit(method.step_round, donate_argnums=(0, 1))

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
    best_round = -1

    # 7. Asynchronous H100 double-buffer iterator setup
    prefetch_buffer = max(1, getattr(config, "data_prefetch", 2))
    if not isinstance(train_loader, H100PrefetchIterator):
        train_iter = H100PrefetchIterator(train_loader, buffer_size=prefetch_buffer, device=device)
    else:
        train_iter = train_loader

    try:
        for r in range(1, config.rounds + 1):
            if r == 1:
                print(
                    f"[fedig] Round 1: Compiling vectorized federated XLA kernel on {dev_str} (GPU usage in nvidia-smi will show 0% during compilation)..."
                )
            round_rng, step_rng = jax.random.split(round_rng)
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = H100PrefetchIterator(train_loader, buffer_size=prefetch_buffer, device=device)
                batch = next(train_iter)

            bx = batch["x"] if isinstance(batch, dict) else batch.x
            by = batch["y"] if isinstance(batch, dict) else batch.y

            t_step0 = time.perf_counter()
            params, opt_state, method_state, round_metrics = step_round_jit(
                params, opt_state, method_state, bx, by, step_rng
            )
            # Ensure completion for timing round 1
            if r == 1:
                step_dur = time.perf_counter() - t_step0
                print(
                    f"[fedig] Round 1 compilation & execution complete ({step_dur:.2f}s). Entering steady-state execution."
                )

            # Logging train round metrics
            log_payload = {f"{config.method}/Train/{k}": v for k, v in round_metrics.items()}
            log_payload["round"] = r

            # Generic / standardized training metrics across all algorithms
            if "loss_mean" in round_metrics:
                log_payload["train/loss"] = round_metrics["loss_mean"]
            if "loss_std" in round_metrics:
                log_payload["train/loss_std"] = round_metrics["loss_std"]

            is_eval_round = (r % config.eval_every == 0) or (r == config.rounds)
            if is_eval_round:
                if has_val:
                    val_loss, val_acc, val_wga, val_group_accs = evaluate_model(
                        method.graphdef,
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
                    val_loss, val_acc, val_wga, val_group_accs = 0.0, 0.0, None, {}

                if val_loss_ema is None:
                    val_loss_ema = float(val_loss)
                else:
                    alpha = getattr(config, "val_loss_ema_alpha", 0.2)
                    val_loss_ema = alpha * float(val_loss) + (1.0 - alpha) * val_loss_ema

                final_val_acc = val_acc
                final_val_wga = val_wga if val_wga is not None else -1.0
                final_val_loss = float(val_loss)
                final_val_loss_ema = val_loss_ema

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

                eval_test_always = getattr(config, "eval_test_always", False)
                should_eval_test = is_better or (r == config.rounds) or (not has_val) or eval_test_always

                if should_eval_test:
                    test_loss, test_acc, test_wga, test_group_accs = evaluate_model(
                        method.graphdef,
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
                    final_test_acc = test_acc
                    final_test_wga = test_wga if test_wga is not None else -1.0
                    final_test_loss = test_loss
                    if is_better:
                        best_val_acc = val_acc
                        best_val_wga = val_wga if val_wga is not None else -1.0
                        best_val_loss = float(val_loss)
                        best_val_loss_ema = val_loss_ema
                        test_acc_at_best_val = test_acc
                        test_wga_at_best_val = test_wga if test_wga is not None else -1.0
                        test_loss_at_best_val = test_loss
                        best_round = r
                elif is_better:
                    best_val_acc = val_acc
                    best_val_wga = val_wga if val_wga is not None else -1.0
                    best_val_loss = float(val_loss)
                    best_val_loss_ema = val_loss_ema
                    best_round = r

                curr_test_loss = final_test_loss if final_test_loss != float("inf") else test_loss_at_best_val
                curr_test_acc = final_test_acc if final_test_acc >= 0.0 else test_acc_at_best_val

                log_payload[f"{config.method}/Val/Loss"] = val_loss
                log_payload[f"{config.method}/Val/LossEMA"] = val_loss_ema
                log_payload[f"{config.method}/Val/Accuracy"] = val_acc
                log_payload[f"{config.method}/Val/BestAccuracy"] = best_val_acc
                log_payload[f"{config.method}/Val/BestLossEMA"] = best_val_loss_ema
                log_payload[f"{config.method}/Test/Loss"] = curr_test_loss
                log_payload[f"{config.method}/Test/Accuracy"] = curr_test_acc
                log_payload[f"{config.method}/Test/AccuracyAtBestVal"] = test_acc_at_best_val
                log_payload["val/loss_ema"] = val_loss_ema
                log_payload["val_loss_ema"] = val_loss_ema
                log_payload["val/best_loss_ema"] = best_val_loss_ema

                # Group metrics logging
                if val_wga is not None:
                    log_payload[f"{config.method}/Val/WGA"] = val_wga
                    log_payload["val/wga"] = val_wga
                    log_payload["val/best_wga"] = best_val_wga
                if test_wga is not None:
                    log_payload[f"{config.method}/Test/WGA"] = test_wga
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
                        "round": r,
                        "val_loss": val_loss,
                        "val_loss_ema": val_loss_ema,
                        "val_acc": val_acc,
                        "val_wga": val_wga,
                        "best_val_loss_ema": best_val_loss_ema,
                        "best_round": best_round,
                        "is_better": is_better,
                    }
                    eval_callback(r, eval_metrics)

                # Periodic progress output to console
                train_loss_val = round_metrics.get("loss_mean", round_metrics.get("loss", float("nan")))
                print(
                    f"[{config.method}] Round {r:3d}/{config.rounds:3d} | "
                    f"Train Loss: {float(train_loss_val):.4f} | "
                    f"Val Loss: {float(val_loss):.4f} | "
                    f"Val Acc: {val_acc * 100:.2f}% | "
                    f"Best Val Acc: {best_val_acc * 100:.2f}%"
                )

            if logger is not None:
                logger.log(log_payload, step=r)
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
        "best_round": best_round,
        "rounds": config.rounds,
    }

    if logger is not None:
        summary_dict = {
            "best_val_acc": best_val_acc,
            "final_val_acc": final_val_acc,
            "final_test_acc": final_test_acc,
            "final_test_loss": final_test_loss,
            "best_round": best_round,
            "val_acc": best_val_acc,
            "test_acc": test_acc_at_best_val,
            "test_loss": test_loss_at_best_val,
            "accuracy": test_acc_at_best_val,
            "loss": test_loss_at_best_val,
            f"{config.method}/best_val_acc": best_val_acc,
            f"{config.method}/test_acc_at_best_val": test_acc_at_best_val,
            f"{config.method}/final_test_loss": final_test_loss,
        }
        if best_val_loss_ema < float("inf"):
            summary_dict["best_val_loss_ema"] = best_val_loss_ema
            summary_dict["final_val_loss_ema"] = final_val_loss_ema
            summary_dict["val_loss_ema"] = best_val_loss_ema
            summary_dict[f"{config.method}/best_val_loss_ema"] = best_val_loss_ema
        if best_val_wga >= 0:
            summary_dict["best_val_wga"] = best_val_wga
            summary_dict["test_wga_at_best_val"] = test_wga_at_best_val
            summary_dict[f"{config.method}/best_val_wga"] = best_val_wga
            summary_dict[f"{config.method}/test_wga_at_best_val"] = test_wga_at_best_val
        logger.log_summary(summary_dict)

    return results
