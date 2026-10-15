"""Optuna hyperparameter sweep for FedIG."""

import argparse
from collections.abc import Callable

import optuna

from fedig.config import ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.federated_runner import run_federated_training
from sweeps.common import (
    DEFAULT_STORAGE,
    build_study_name,
    create_study_with_retry,
    extract_objective_value,
    get_metric_direction,
)


def make_objective(
    dataset: str = "irm_prob_colored_mnist",
    model: str = "simple_cnn",
    clients: int = 2,
    rounds: int = 50,
    seed: int = 42,
    data_dir: str | None = None,
    skew_mode: str = "unidirectional",
    no_log: bool = False,
    storage: str | None = None,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    eval_every: int = 5,
    precision: str = "bfloat16",
    data_workers: int = 0,
    data_threads: int = 4,
    data_prefetch: int = 4,
    max_samples_eval: int | None = None,
    metric: str = "val_loss_ema",
    **kwargs,
) -> Callable[[optuna.Trial], float]:
    """Create objective function for FedIG hyperparameter sweep."""

    def objective(trial: optuna.Trial) -> float:
        optimizer = trial.suggest_categorical("optimizer", ["adam", "sgd"])
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        mu = trial.suggest_float("mu", 1e-4, 1e-1, log=True)
        lambda_min = trial.suggest_float("lambda_min", -50.0, -1.0)
        beta = trial.suggest_categorical("beta", [0.0, 0.5, 0.9])
        use_projection = trial.suggest_categorical("use_projection", [True, False])

        group_suffix = f"-{skew_mode}" if skew_mode != "unidirectional" else ""
        config = ExperimentConfig(
            method="fedig",
            model=model,  # type: ignore
            dataset=dataset,  # type: ignore
            precision=precision,  # type: ignore
            num_clients=clients,
            rounds=rounds,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            eval_every=eval_every,
            model_selection_metric=metric,  # type: ignore
            seed=seed,
            data_dir=data_dir,
            skew_mode=skew_mode,
            data_workers=data_workers,
            data_threads=data_threads,
            data_prefetch=data_prefetch,
            max_samples_eval=max_samples_eval,
            optimizer=optimizer,
            learning_rate=learning_rate,
            mu=mu,
            lambda_min=lambda_min,
            beta=beta,
            use_projection=use_projection,
            no_log=no_log,
            wandb_group=f"fedig-sweep-{dataset}{group_suffix}",
            wandb_name=f"trial_{trial.number}_lr_{learning_rate:.2e}_mu_{mu:.2e}",
            wandb_tags=["sweep", "fedig", dataset, f"trial_{trial.number}"],
        )

        def eval_callback(step: int, metrics: dict) -> None:
            val_metric = metrics.get(metric, metrics.get("val_loss_ema", metrics.get("val_loss", float("inf"))))
            trial.report(val_metric, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        logger = WandbLogger(config) if not no_log else None
        try:
            results = run_federated_training(config, logger=logger, eval_callback=eval_callback)
            obj_val = extract_objective_value(results, metric=metric)
            trial.set_user_attr("best_round", results["best_round"])
            trial.set_user_attr("best_val_loss_ema", results.get("best_val_loss_ema"))
            trial.set_user_attr("final_loss", results["final_test_loss"])
            trial.set_user_attr("test_acc_at_best_val", results["test_acc"])
            if results.get("test_wga") is not None:
                trial.set_user_attr("test_wga_at_best_val", results["test_wga"])
            if results.get("best_val_wga") is not None:
                trial.set_user_attr("best_val_wga", results["best_val_wga"])
            if results.get("best_val_acc") is not None:
                trial.set_user_attr("best_val_acc", results["best_val_acc"])
            if logger is not None:
                logger.log_summary(
                    {
                        "trial/value": obj_val,
                        "trial/number": trial.number,
                        "trial/state": "COMPLETE",
                        **trial.params,
                    }
                )
            return obj_val
        except optuna.TrialPruned:
            if logger is not None:
                logger.log_summary(
                    {
                        "trial/number": trial.number,
                        "trial/state": "PRUNED",
                        **trial.params,
                    }
                )
            raise
        except Exception as e:
            if logger is not None:
                logger.log_summary(
                    {
                        "trial/number": trial.number,
                        "trial/state": "FAIL",
                        "error": str(e),
                    }
                )
            raise
        finally:
            if logger is not None:
                logger.finish()

    return objective


def run_sweep(
    dataset: str = "irm_prob_colored_mnist",
    model: str = "simple_cnn",
    clients: int = 2,
    rounds: int = 50,
    n_trials: int = 20,
    seed: int = 42,
    data_dir: str | None = None,
    skew_mode: str = "unidirectional",
    storage: str | None = DEFAULT_STORAGE,
    no_log: bool = False,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    eval_every: int = 5,
    precision: str = "bfloat16",
    data_workers: int = 0,
    data_threads: int = 4,
    data_prefetch: int = 4,
    max_samples_eval: int | None = None,
    metric: str = "val_loss_ema",
    direction: str | None = None,
    **kwargs,
) -> optuna.Study:
    """Run FedIG Optuna sweep."""
    resolved_direction = direction if direction is not None else get_metric_direction(metric)
    study_name = build_study_name("fedig", dataset, clients, rounds, skew_mode=skew_mode, batch_size=batch_size)
    pruner = optuna.pruners.HyperbandPruner(
        min_resource=min(6, rounds),
        max_resource=rounds,
        reduction_factor=3,
    )
    study = create_study_with_retry(study_name=study_name, storage=storage, pruner=pruner, direction=resolved_direction)
    objective = make_objective(
        dataset=dataset,
        model=model,
        clients=clients,
        rounds=rounds,
        seed=seed,
        data_dir=data_dir,
        skew_mode=skew_mode,
        no_log=no_log,
        storage=storage,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        eval_every=eval_every,
        precision=precision,
        data_workers=data_workers,
        data_threads=data_threads,
        data_prefetch=data_prefetch,
        max_samples_eval=max_samples_eval,
        metric=metric,
        **kwargs,
    )
    study.optimize(objective, n_trials=n_trials)
    print(f"FedIG Sweep finished! Best trial loss: {study.best_trial.value:.4f}")
    print(f"Best parameters: {study.best_trial.params}")
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FedIG Hyperparameter Sweep")
    parser.add_argument("--dataset", type=str, default="irm_prob_colored_mnist")
    parser.add_argument("--model", type=str, default="simple_cnn")
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument(
        "--skew-mode",
        type=str,
        default="unidirectional",
        choices=["unidirectional", "bidirectional", "extreme"],
        help="Client correlation skew mode (unidirectional, bidirectional, extreme)",
    )
    parser.add_argument(
        "--storage", type=str, default=DEFAULT_STORAGE, help="Optuna storage URI (default: sqlite:///optuna.db)"
    )
    parser.add_argument(
        "--metric", type=str, default="val_loss_ema", help="Validation metric to optimize (default: val_loss_ema)"
    )
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["minimize", "maximize"],
        help="Optimization direction (inferred from metric if not specified)",
    )
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    run_sweep(
        dataset=args.dataset,
        model=args.model,
        clients=args.clients,
        rounds=args.rounds,
        n_trials=args.n_trials,
        data_dir=args.data_dir,
        skew_mode=args.skew_mode,
        storage=args.storage,
        no_log=args.no_log,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        eval_every=args.eval_every,
        metric=args.metric,
        direction=args.direction,
    )
