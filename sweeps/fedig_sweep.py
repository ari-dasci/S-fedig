"""Optuna hyperparameter sweep for FedIG."""

import argparse
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna

from fedig.config import ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.federated_runner import run_federated_training
from sweeps.common import (
    DEFAULT_STORAGE,
    build_study_name,
    create_study_with_retry,
    extract_objective_value,
    get_camelyon_pruner,
    get_camelyon_sampler,
    get_metric_direction,
    get_tpe_sampler,
    run_stage2_verification,
    update_best_config_file,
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
    two_stage: bool = False,
    test_domain: str | None = None,
    val_source: str = "target",
    pretrained: bool = False,
    **kwargs,
) -> Callable[[optuna.Trial], float]:
    """Create objective function for FedIG hyperparameter sweep."""

    def objective(trial: optuna.Trial) -> float:
        if two_stage or dataset in ("camelyon17", "fed_isic2019"):
            optimizer = "adam"
            learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
            mu = trial.suggest_float("mu", 1e-4, 1e-1, log=True)
            lambda_min = trial.suggest_float("lambda_min", -50.0, -1.0)
            beta = trial.suggest_categorical("beta", [0.0, 0.5, 0.9])
            use_projection = False
        else:
            optimizer = trial.suggest_categorical("optimizer", ["adam", "sgd"])
            learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
            mu = trial.suggest_float("mu", 1e-4, 1e-1, log=True)
            lambda_min = trial.suggest_float("lambda_min", -50.0, -1.0)
            beta = trial.suggest_categorical("beta", [0.0, 0.5, 0.9])
            use_projection = trial.suggest_categorical("use_projection", [True, False])

        group_suffix = f"-{skew_mode}" if skew_mode != "unidirectional" else ""
        if test_domain:
            group_suffix += f"-{test_domain}"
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
            test_domain=test_domain,
            val_source=val_source,  # type: ignore
            pretrained=pretrained,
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
            if np.isnan(val_metric) or np.isinf(val_metric) or val_metric > 1e4:
                raise optuna.TrialPruned()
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
    n_trials: int | None = None,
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
    two_stage: bool | None = None,
    stage2_seeds: int = 3,
    stage2_top_k: int = 5,
    output_config_file: str | None = None,
    pruner: str = "nop",
    test_domain: str | None = None,
    val_source: str = "target",
    pretrained: bool = False,
    **kwargs,
) -> optuna.Study:
    """Run FedIG Optuna sweep with optional Two-Stage Racing."""
    is_two_stage = (dataset in ("camelyon17", "fed_isic2019")) if two_stage is None else two_stage
    resolved_direction = direction if direction is not None else get_metric_direction(metric)
    study_name = build_study_name(
        "fedig", dataset, clients, rounds, skew_mode=skew_mode, batch_size=batch_size, test_domain=test_domain
    )
    d = 4 if is_two_stage else 6

    if is_two_stage:
        active_pruner = get_camelyon_pruner(rounds=rounds, pruner_type=pruner)
        if dataset in ("fed_isic2019", "pacs"):
            sampler = get_tpe_sampler(d=d, seed=seed, n_startup_trials=10)
        else:
            sampler = get_camelyon_sampler(d=d, seed=seed)
        effective_trials = n_trials if n_trials is not None else int(9 * d)
    else:
        active_pruner = optuna.pruners.HyperbandPruner(
            min_resource=min(6, rounds),
            max_resource=rounds,
            reduction_factor=3,
        )
        if dataset in ("fed_isic2019", "pacs"):
            sampler = get_tpe_sampler(d=d, seed=seed, n_startup_trials=10)
        else:
            sampler = None
        effective_trials = n_trials if n_trials is not None else 20

    study = create_study_with_retry(
        study_name=study_name,
        storage=storage,
        pruner=active_pruner,
        sampler=sampler,
        direction=resolved_direction,
    )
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
        two_stage=is_two_stage,
        test_domain=test_domain,
        val_source=val_source,
        pretrained=pretrained,
        **kwargs,
    )
    study.optimize(objective, n_trials=effective_trials)
    print(f"FedIG Stage 1 finished! Best trial metric: {study.best_trial.value:.4f}")
    print(f"Best parameters (Stage 1): {study.best_trial.params}")

    if is_two_stage:

        def make_cfg(params: dict[str, Any], s: int) -> ExperimentConfig:
            group_suffix = f"-{skew_mode}" if skew_mode != "unidirectional" else ""
            if test_domain:
                group_suffix += f"-{test_domain}"
            cfg_kwargs = {
                "method": "fedig",
                "model": model,
                "dataset": dataset,
                "precision": precision,
                "num_clients": clients,
                "rounds": rounds,
                "batch_size": batch_size,
                "eval_batch_size": eval_batch_size,
                "eval_every": eval_every,
                "model_selection_metric": metric,
                "seed": s,
                "data_dir": data_dir,
                "skew_mode": skew_mode,
                "data_workers": data_workers,
                "data_threads": data_threads,
                "data_prefetch": data_prefetch,
                "max_samples_eval": max_samples_eval,
                "test_domain": test_domain,
                "val_source": val_source,
                "pretrained": pretrained,
                "no_log": no_log,
                "wandb_group": f"fedig-stage2-{dataset}{group_suffix}",
                "wandb_name": f"stage2_seed_{s}",
                "wandb_tags": ["sweep_stage2", "fedig", dataset, f"seed_{s}"],
            }
            cfg_kwargs.update(params)
            if "optimizer" not in cfg_kwargs:
                cfg_kwargs["optimizer"] = "adam"
            if "use_projection" not in cfg_kwargs:
                cfg_kwargs["use_projection"] = False
            return ExperimentConfig(**cfg_kwargs)

        stage2_results = run_stage2_verification(
            study=study,
            make_config_fn=make_cfg,
            train_fn=lambda cfg: run_federated_training(cfg, logger=None),
            base_seed=seed,
            top_k=stage2_top_k,
            n_seeds=stage2_seeds,
            metric=metric,
            direction=resolved_direction,
        )

        cfg_file = output_config_file or f"configs/best_{dataset}.json"
        best_p = dict(stage2_results["best_params"])
        if "optimizer" not in best_p:
            best_p["optimizer"] = "adam"
        if "use_projection" not in best_p:
            best_p["use_projection"] = False
        update_best_config_file(cfg_file, "fedig", best_p)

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
    parser.add_argument("--two-stage", dest="two_stage", action="store_true", default=None)
    parser.add_argument("--no-two-stage", dest="two_stage", action="store_false", default=None)
    parser.add_argument("--stage2-seeds", type=int, default=3, help="Number of total seeds in Stage 2 verification")
    parser.add_argument("--stage2-top-k", type=int, default=5, help="Number of top configs to verify in Stage 2")
    parser.add_argument("--output-config-file", type=str, default=None, help="Path to export verified best config JSON")
    parser.add_argument(
        "--pruner",
        type=str,
        default="nop",
        choices=["nop", "median", "hyperband"],
        help="Pruner type (default: nop for two-stage)",
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default=None,
        help="Held-out domain for testing (default: 'cartoon' for PACS)",
    )
    parser.add_argument(
        "--val-source",
        type=str,
        default="target",
        choices=["target", "train"],
        help="Validation split source ('target' held out from test domain for sweeps/HPO, 'train' from training clients)",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        default=False,
        help="Use ImageNet pretrained weights for backbones (ResNet-18 / EfficientNet-B0)",
    )
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    clients = args.clients
    if args.dataset == "pacs" and clients == 2:
        clients = 3
    elif args.dataset == "fed_isic2019" and clients == 2:
        clients = 4
    test_domain = args.test_domain or (
        "5" if args.dataset == "fed_isic2019" else ("cartoon" if args.dataset == "pacs" else None)
    )
    model = args.model
    if args.dataset in ("fed_isic2019", "pacs", "vlcs") and model == "simple_cnn":
        model = "resnet18"

    batch_size = args.batch_size
    if args.dataset == "fed_isic2019" and batch_size == 64:
        batch_size = 16
    elif args.dataset == "pacs" and batch_size == 64:
        batch_size = 32

    eval_batch_size = args.eval_batch_size
    if args.dataset in ("fed_isic2019", "pacs") and eval_batch_size == 256:
        eval_batch_size = 64

    run_sweep(
        dataset=args.dataset,
        model=model,
        clients=clients,
        rounds=args.rounds,
        n_trials=args.n_trials,
        data_dir=args.data_dir,
        skew_mode=args.skew_mode,
        storage=args.storage,
        no_log=args.no_log,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        eval_every=args.eval_every,
        metric=args.metric,
        direction=args.direction,
        two_stage=args.two_stage,
        stage2_seeds=args.stage2_seeds,
        stage2_top_k=args.stage2_top_k,
        output_config_file=args.output_config_file,
        pruner=args.pruner,
        test_domain=test_domain,
        val_source=args.val_source,
        pretrained=args.pretrained,
    )
