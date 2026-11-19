"""Training loop shared by the federated methods and the centralized V-REx baseline."""

import time
from collections.abc import Callable
from typing import Any

import jax
import numpy as np

from fedig.config import ExperimentConfig
from fedig.data import get_federated_data
from fedig.data.loader import H100PrefetchIterator, get_default_accelerator_device
from fedig.logging import WandbLogger
from fedig.training.common import (
    augmentation_of,
    build_method,
    build_model,
    compute_dtype_of,
    learning_rate_schedule,
    make_train_step,
    normalization_stats,
)
from fedig.training.evaluation import EvalResult, evaluate, prepare_eval_set

INF = float("inf")


class EvalTracker:
    """Validation-based model selection and the bookkeeping of best / final val and test metrics.

    The test split is evaluated when validation improves, at the final step, when there is no validation split, or
    every eval when ``eval_test_always`` is set. It is never used for selection, except that Colored MNIST with
    ``val_source="test_env"`` puts the test environment inside validation by design.
    """

    def __init__(self, config: ExperimentConfig, prefix: str):
        self.config = config
        self.prefix = prefix
        self.val_loss_ema: float | None = None
        self.best = {"val_acc": -1.0, "val_wga": -1.0, "val_bal_acc": -1.0, "val_loss": INF, "val_loss_ema": INF}
        self.best.update(test_acc=-1.0, test_wga=-1.0, test_bal_acc=-1.0, test_loss=INF)
        self.final = {"val_acc": -1.0, "val_wga": -1.0, "val_bal_acc": -1.0, "val_loss": INF, "val_loss_ema": INF}
        self.final.update(test_acc=-1.0, test_wga=-1.0, test_bal_acc=-1.0, test_loss=INF)
        self.final_group_accs: dict[int, float] = {}
        self.best_round = -1

    def _is_better(self, val: EvalResult, val_loss_ema: float) -> bool:
        metric = self.config.model_selection_metric
        if metric == "val_loss_ema":
            return val_loss_ema < self.best["val_loss_ema"]
        if metric == "val_loss":
            return val.loss < self.best["val_loss"]
        if metric == "val_bal_acc":
            return val.bal_acc > self.best["val_bal_acc"]
        # val_acc / val_wga: use worst-group accuracy when groups exist (Sagawa et al.), else accuracy.
        if val.wga is not None:
            return val.wga > self.best["val_wga"]
        return val.acc > self.best["val_acc"]

    def update(
        self, step: int, is_last: bool, val: EvalResult, has_val: bool, eval_test: Callable[[], EvalResult]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Record one evaluation; returns (log payload, eval-callback metrics)."""
        alpha = self.config.val_loss_ema_alpha
        ema = val.loss if self.val_loss_ema is None else alpha * val.loss + (1.0 - alpha) * self.val_loss_ema
        self.val_loss_ema = ema
        val_metrics = dict(
            val_acc=val.acc,
            val_wga=-1.0 if val.wga is None else val.wga,
            val_bal_acc=val.bal_acc,
            val_loss=val.loss,
            val_loss_ema=ema,
        )
        self.final.update(val_metrics)
        self.final_group_accs = val.group_accs

        # Early checkpoints are never selected (see ExperimentConfig.selection_start_fraction).
        eligible = step >= (self.config.selection_start_fraction or 0.0) * self.config.total_steps
        is_better = eligible and self._is_better(val, ema)
        test = None
        test_metrics: dict[str, float] = {}
        if is_better or is_last or not has_val or self.config.eval_test_always:
            test = eval_test()
            test_metrics = dict(
                test_acc=test.acc,
                test_wga=-1.0 if test.wga is None else test.wga,
                test_bal_acc=test.bal_acc,
                test_loss=test.loss,
            )
            self.final.update(test_metrics)
        if is_better:
            self.best.update(val_metrics, **test_metrics)
            self.best_round = step

        p = self.prefix
        cur_test_loss = self.final["test_loss"] if self.final["test_loss"] != INF else self.best["test_loss"]
        cur_test_acc = self.final["test_acc"] if self.final["test_acc"] >= 0.0 else self.best["test_acc"]
        cur_test_bal = self.final["test_bal_acc"] if self.final["test_bal_acc"] >= 0.0 else self.best["test_bal_acc"]
        payload: dict[str, Any] = {
            f"{p}/Val/Loss": val.loss,
            f"{p}/Val/LossEMA": ema,
            f"{p}/Val/Accuracy": val.acc,
            f"{p}/Val/BestAccuracy": self.best["val_acc"],
            f"{p}/Val/BestLossEMA": self.best["val_loss_ema"],
            f"{p}/Test/Loss": cur_test_loss,
            f"{p}/Test/Accuracy": cur_test_acc,
            f"{p}/Test/AccuracyAtBestVal": self.best["test_acc"],
            f"{p}/Val/BalancedAccuracy": val.bal_acc,
            f"{p}/Val/BestBalancedAccuracy": self.best["val_bal_acc"],
            f"{p}/Test/BalancedAccuracy": cur_test_bal,
            f"{p}/Test/BalancedAccuracyAtBestVal": self.best["test_bal_acc"],
            "val/bal_acc": val.bal_acc,
            "test/bal_acc": cur_test_bal,
            "test/bal_acc_at_best_val": self.best["test_bal_acc"],
            "val/loss_ema": ema,
            "val_loss_ema": ema,
            "val/best_loss_ema": self.best["val_loss_ema"],
            "test/loss": cur_test_loss,
            "test/acc": cur_test_acc,
            "test/test_acc_at_best_val": self.best["test_acc"],
            "val_acc": val.acc,
            "val_loss": val.loss,
            "accuracy": cur_test_acc,
            "loss": cur_test_loss,
        }
        if val.wga is not None:
            payload.update({f"{p}/Val/WGA": val.wga, "val/wga": val.wga, "val/best_wga": self.best["val_wga"]})
        if test is not None and test.wga is not None:
            payload.update(
                {f"{p}/Test/WGA": test.wga, "test/wga": test.wga, "test/wga_at_best_val": self.best["test_wga"]}
            )
        payload.update({f"val/group_{g}_acc": a for g, a in val.group_accs.items()})
        if test is not None:
            payload.update({f"test/group_{g}_acc": a for g, a in test.group_accs.items()})

        callback_metrics = {
            "round": step,
            "val_loss": val.loss,
            "val_loss_ema": ema,
            "val_acc": val.acc,
            "val_wga": val.wga,
            "val_bal_acc": val.bal_acc,
            "best_val_loss_ema": self.best["val_loss_ema"],
            "best_round": self.best_round,
            "is_better": is_better,
            "val_group_accs": dict(val.group_accs),
            "test_group_accs": None if test is None else dict(test.group_accs),
            "test_acc": None if test is None else test.acc,
        }
        return payload, callback_metrics

    def results(self, total_steps: int) -> dict[str, Any]:
        b, f = self.best, self.final
        pos = lambda v: v if v >= 0 else None  # noqa: E731
        finite = lambda v: v if v < INF else None  # noqa: E731
        return {
            "best_val_acc": b["val_acc"],
            "best_val_wga": pos(b["val_wga"]),
            "best_val_bal_acc": pos(b["val_bal_acc"]),
            "best_val_loss": finite(b["val_loss"]),
            "best_val_loss_ema": finite(b["val_loss_ema"]),
            "best_test_acc": b["test_acc"],
            "test_acc": b["test_acc"],
            "test_wga": pos(b["test_wga"]),
            "test_bal_acc": pos(b["test_bal_acc"]),
            "test_loss": b["test_loss"],
            "final_val_acc": f["val_acc"],
            "final_val_bal_acc": pos(f["val_bal_acc"]),
            "final_val_wga": pos(f["val_wga"]),
            "final_val_loss": finite(f["val_loss"]),
            "final_val_loss_ema": finite(f["val_loss_ema"]),
            "final_group_accs": self.final_group_accs,
            "final_test_acc": f["test_acc"],
            "final_test_wga": pos(f["test_wga"]),
            "final_test_bal_acc": pos(f["test_bal_acc"]),
            "final_test_loss": f["test_loss"],
            "best_round": self.best_round,
            "rounds": total_steps,
        }

    def summary(self) -> dict[str, Any]:
        b, f, p = self.best, self.final, self.prefix
        summary = {
            "best_val_acc": b["val_acc"],
            "final_val_acc": f["val_acc"],
            "final_test_acc": f["test_acc"],
            "final_test_loss": f["test_loss"],
            "best_round": self.best_round,
            "val_acc": b["val_acc"],
            "test_acc": b["test_acc"],
            "test_loss": b["test_loss"],
            "accuracy": b["test_acc"],
            "loss": b["test_loss"],
            f"{p}/best_val_acc": b["val_acc"],
            f"{p}/test_acc_at_best_val": b["test_acc"],
            f"{p}/final_test_loss": f["test_loss"],
            "best_val_bal_acc": b["val_bal_acc"],
            "test_bal_acc": b["test_bal_acc"],
            "final_test_bal_acc": f["test_bal_acc"],
            f"{p}/test_bal_acc_at_best_val": b["test_bal_acc"],
        }
        if b["val_loss_ema"] < INF:
            summary.update(
                {
                    "best_val_loss_ema": b["val_loss_ema"],
                    "final_val_loss_ema": f["val_loss_ema"],
                    "val_loss_ema": b["val_loss_ema"],
                    f"{p}/best_val_loss_ema": b["val_loss_ema"],
                }
            )
        if b["val_wga"] >= 0:
            summary.update(
                {
                    "best_val_wga": b["val_wga"],
                    "test_wga_at_best_val": b["test_wga"],
                    f"{p}/best_val_wga": b["val_wga"],
                    f"{p}/test_wga_at_best_val": b["test_wga"],
                }
            )
        return summary


def run_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
    eval_callback: Callable[[int, dict[str, Any]], None] | None = None,
    state_callback: Callable[[int, Any, Any], None] | None = None,
) -> dict[str, Any]:
    """Run one experiment (federated method or centralized V-REx) as configured.

    ``state_callback(step, method, state)`` runs after every evaluation, for analyses that need the model itself
    (e.g. logits on probe images: ``nnx.merge(method.eval_graphdef, state.params, state.model_state)``).

    Returns validation-selected results: ``best_val_*`` / ``best_round`` are chosen on validation and
    ``test_*`` is the test performance at that round; ``final_*`` come from the last evaluation.
    """
    model_rng, round_rng = jax.random.split(jax.random.PRNGKey(config.seed))
    device = get_default_accelerator_device()
    dev_str = str(device)
    if "cuda" not in dev_str.lower() and "gpu" not in dev_str.lower():
        print(f"[fedig WARNING] JAX is executing on {dev_str}, not on a GPU accelerator.")

    train_loader, val_split, test_split = get_federated_data(config)
    has_val = len(val_split.y) > 0
    sample_x = val_split.x if has_val else test_split.x
    image_input = sample_x.ndim == 4
    model = build_model(config, sample_x, model_rng)
    method = build_method(config, model, getattr(train_loader, "num_clients", config.num_clients or 0), image_input)
    augmentation = augmentation_of(config, image_input)
    train_step = make_train_step(method, augmentation)
    state = method.init_state()

    mean, std = normalization_stats(config, image_input)
    val_set = prepare_eval_set(val_split.x, val_split.y, val_split.groups, config.eval_batch_size, device)
    test_set = prepare_eval_set(test_split.x, test_split.y, test_split.groups, config.eval_batch_size, device)

    def run_eval(eval_set):
        return evaluate(
            method.eval_graphdef,
            state.params,
            state.model_state,
            eval_set,
            config.num_classes,
            loss_type=config.loss_type,
            compute_dtype=compute_dtype_of(config),
            normalize_mean=mean,
            normalize_std=std,
            eval_transform=None if augmentation is None else augmentation.eval,
        )

    is_vrex = config.method == "vrex"
    prefix = "VReX" if is_vrex else config.method
    tracker = EvalTracker(config, prefix)
    total, rps = config.total_steps, config.rounds_per_step
    assert rps is not None

    def new_iter() -> H100PrefetchIterator:
        return H100PrefetchIterator(
            train_loader, buffer_size=max(1, config.data_prefetch), device=device, rounds_per_step=rps
        )

    lr_schedule = learning_rate_schedule(config)
    train_iter = new_iter()
    try:
        for block_start in range(0, total, rps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter.close()
                train_iter = new_iter()
                batch = next(train_iter)

            round_rng, step_rng = jax.random.split(round_rng)
            t0 = time.perf_counter()
            state, block_metrics = train_step(state, batch["x"], batch["y"], step_rng)
            block_metrics = jax.device_get(block_metrics)  # one host sync per fused block
            if block_start == 0:
                print(f"[fedig] First block ({rps} rounds) compiled and executed in {time.perf_counter() - t0:.2f}s")

            for i in range(rps):
                step = block_start + i + 1
                round_metrics = {k: np.asarray(v)[i] for k, v in block_metrics.items()}
                payload: dict[str, Any] = {f"{prefix}/Train/{k}": v for k, v in round_metrics.items()}
                payload["epoch" if is_vrex else "round"] = step
                payload["train/loss"] = round_metrics.get("loss_vrex", round_metrics["loss_mean"])
                if "loss_std" in round_metrics:
                    payload["train/loss_std"] = round_metrics["loss_std"]
                # Learning rate of this round's update (optax counts from 0).
                payload["train/lr"] = float(lr_schedule(step - 1)) if callable(lr_schedule) else lr_schedule

                is_last = step == total
                if step % config.eval_every == 0 or is_last:
                    val = run_eval(val_set) if has_val else EvalResult(0.0, 0.0, None, {})
                    eval_payload, cb_metrics = tracker.update(step, is_last, val, has_val, lambda: run_eval(test_set))
                    payload.update(eval_payload)
                    if eval_callback is not None:
                        if is_vrex:
                            cb_metrics.update(epoch=step, best_epoch=tracker.best_round)
                        eval_callback(step, cb_metrics)
                    if state_callback is not None:
                        state_callback(step, method, state)
                    print(
                        f"[{config.method}] {'Epoch' if is_vrex else 'Round'} {step:4d}/{total} | "
                        f"Train Loss: {float(payload['train/loss']):.4f} | Val Loss: {val.loss:.4f} | "
                        f"Val Acc: {val.acc * 100:.2f}% | Val Bal Acc: {val.bal_acc * 100:.2f}% | "
                        f"Best Val Acc: {tracker.best['val_acc'] * 100:.2f}%"
                    )
                if logger is not None:
                    logger.log(payload, step=step)
    finally:
        train_iter.close()
        if hasattr(train_loader, "close"):
            train_loader.close()

    results = tracker.results(total)
    if is_vrex:
        results.update(best_epoch=results["best_round"], epochs=total)
    if logger is not None:
        logger.log_summary(tracker.summary())
    return results


def run_federated_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
    eval_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Federated training entry point (fedig / fedavg / fedsr / fediir)."""
    if config.method == "vrex":
        raise ValueError("Use run_centralized_training for the centralized V-REx baseline.")
    return run_training(config, logger, eval_callback)


def run_centralized_training(
    config: ExperimentConfig,
    logger: WandbLogger | None = None,
    eval_callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Centralized V-REx entry point: each training domain is one environment."""
    if config.method != "vrex":
        raise ValueError(f"Centralized training only supports method='vrex', got '{config.method}'.")
    return run_training(config, logger, eval_callback)
