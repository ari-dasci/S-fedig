"""Optuna hyperparameter sweeps for every method, with optional Two-Stage Racing.

Usage:
    uv run python -m sweeps.sweep --method fedig --dataset pacs --rounds 200 --n-trials 30
"""

import argparse
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import optuna

from fedig.cli import add_benchmark_args, benchmark_kwargs
from fedig.config import DOMAINBED_DATASETS, ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.runner import run_training
from sweeps.common import (
    DEFAULT_STORAGE,
    best_config_path,
    build_study_name,
    config_variant,
    create_study_with_retry,
    extract_objective_value,
    get_camelyon_pruner,
    get_camelyon_sampler,
    get_metric_direction,
    get_sobol_sampler,
    get_tpe_sampler,
    run_stage2_verification,
    update_best_config_file,
)

TWO_STAGE_DATASETS = ("camelyon17", "fed_isic2019")
TPE_DATASETS = ("fed_isic2019", "civil_comments", "irm_prob_colored_mnist", "synth01", "synth01_l", *DOMAINBED_DATASETS)


@dataclass(frozen=True)
class SearchSpace:
    """Method-specific hyperparameters sampled on top of the shared optimizer / learning-rate space."""

    suggest: Callable[[optuna.Trial, bool], dict[str, Any]]  # (trial, two_stage) -> params
    # Search dimensionality (two-stage, full) including the shared optimizer / learning rate / weight decay,
    # used to size the sampler and the two-stage trial budget (9 * d).
    dims: tuple[int, int]
    defaults: dict[str, Any] = field(default_factory=dict)  # values fixed in the two-stage space


def _fedig_space(trial: optuna.Trial, two_stage: bool) -> dict[str, Any]:
    # lambda_k spread around 1/K is (loss_k - mean) / (2 mu K): mu ~ 1e-3 extrapolates strongly, mu ~ 10 is
    # close to FedAvg. lambda_min down to -50 is nearly unbounded; momentum smooths single-minibatch losses.
    return {
        "mu": trial.suggest_float("mu", 1e-3, 10.0, log=True),
        "lambda_min": trial.suggest_float("lambda_min", -50.0, 0.0),
        "beta": trial.suggest_categorical("beta", [0.0, 0.5, 0.9, 0.99]),
    }


def _vrex_space(trial: optuna.Trial, two_stage: bool) -> dict[str, Any]:
    return {"variance_weight": trial.suggest_float("variance_weight", 1e-2, 1e2, log=True)}


def _fedsr_space(trial: optuna.Trial, two_stage: bool) -> dict[str, Any]:
    params = {
        "l2r_coeff": trial.suggest_float("l2r_coeff", 1e-4, 1e-1, log=True),
        "cmi_coeff": trial.suggest_float("cmi_coeff", 1e-5, 1e-2, log=True),
    }
    if not two_stage:
        params["stats_momentum"] = trial.suggest_categorical("stats_momentum", [0.8, 0.9, 0.95])
    return params


SEARCH_SPACES: dict[str, SearchSpace] = {
    "fedig": SearchSpace(_fedig_space, (5, 6), {"use_projection": True}),
    "fedavg": SearchSpace(lambda t, _: {}, (2, 3)),
    "fedsr": SearchSpace(_fedsr_space, (4, 6), {"stats_momentum": 0.9}),
    "fediir": SearchSpace(lambda t, _: {"gamma": t.suggest_float("gamma", 0.1, 10.0, log=True)}, (3, 4)),
    "vrex": SearchSpace(_vrex_space, (3, 4)),
}

# Per-dataset overrides of the method spaces, for datasets whose penalty scale lies outside the shared ranges (ranges and
# reasons in docs/datasets.md). Colored MNIST (K=2): FedIG's mu maps to V-REx's w = 1/(8 mu), and both cover w in
# [10, 1e4] around the upstream V-REx weight (~1e4). FedIG runs without momentum and with a non-binding bound, which
# makes it V-REx's update: on CMNIST momentum and a binding lambda_min only hurt (beta 0.99: 0.59, lambda_min -3:
# 0.58, against 0.67 for both off).
DATASET_SEARCH_SPACES: dict[tuple[str, str], SearchSpace] = {
    ("irm_prob_colored_mnist", "fedig"): SearchSpace(
        lambda t, _: {"mu": t.suggest_float("mu", 1.25e-5, 1.25e-2, log=True)},
        (3, 4),
        {"use_projection": True, "beta": 0.0, "lambda_min": -500.0},
    ),
    # FedIIR: the shared gamma <= 10 left the penalty inert (top trials = untrained constant predictors, the only
    # learning trial at the upper edge). No scale estimate yet, so a wide range; check the edges after the sweep.
    ("irm_prob_colored_mnist", "fediir"): SearchSpace(
        lambda t, _: {"gamma": t.suggest_float("gamma", 1.0, 1e6, log=True)}, (3, 4)
    ),
    ("irm_prob_colored_mnist", "vrex"): SearchSpace(
        lambda t, _: {"variance_weight": t.suggest_float("variance_weight", 10.0, 1e4, log=True)}, (3, 4)
    ),
}
# synth01 has Colored MNIST's structure (K=2, binary, label noise 0.2 vs 0.25, background as colour), so its penalty
# scales are taken to match; the model zoo's strengths (FedIG mu 1.25e-4..1.25e-2, V-REx 10..1e3, FedIIR 10..1e5)
# lie inside these ranges.
DATASET_SEARCH_SPACES.update(
    {
        (d, m): DATASET_SEARCH_SPACES[("irm_prob_colored_mnist", m)]
        for d in ("synth01", "synth01_l")
        for m in ("fedig", "fediir", "vrex")
    }
)


def search_space(method: str, dataset: str | None = None) -> SearchSpace:
    """The dataset's override from :data:`DATASET_SEARCH_SPACES`, else the shared space of ``method``."""
    return DATASET_SEARCH_SPACES.get((dataset, method), SEARCH_SPACES[method])


def suggest_params(
    method: str,
    trial: optuna.Trial,
    two_stage: bool,
    fixed: dict[str, Any] | None = None,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Shared optimizer / learning-rate / weight-decay space plus the method-specific space.

    ``fixed`` (``optimizer`` / ``learning_rate``) holds those values constant instead of sampling them.
    """
    fixed = fixed or {}
    params: dict[str, Any] = {}
    if "optimizer" in fixed:
        params["optimizer"] = fixed["optimizer"]
    elif two_stage:
        params["optimizer"] = "adam"
    else:
        params["optimizer"] = trial.suggest_categorical("optimizer", ["adam", "sgd"])
    if "learning_rate" in fixed:
        params["learning_rate"] = fixed["learning_rate"]
    else:
        params["learning_rate"] = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    # Tuned for every method so no baseline gets an extra regularizer (coupled L2, see build_optimizer).
    params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    space = search_space(method, dataset)
    return {**params, **space.defaults, **space.suggest(trial, two_stage)}


def complete_params(
    method: str, params: dict[str, Any], fixed: dict[str, Any] | None = None, dataset: str | None = None
) -> dict[str, Any]:
    """Fill values that are fixed (not sampled) in the two-stage / dataset space or by ``--fixed-*``."""
    return {"optimizer": "adam", **search_space(method, dataset).defaults, **params, **(fixed or {})}


def fixed_params_of(args: argparse.Namespace) -> dict[str, Any]:
    """Hyperparameters held fixed by ``--fixed-optimizer`` / ``--fixed-lr``."""
    fixed: dict[str, Any] = {}
    if args.fixed_optimizer is not None:
        fixed["optimizer"] = args.fixed_optimizer
    if args.fixed_lr is not None:
        fixed["learning_rate"] = args.fixed_lr
    return fixed


def base_config(
    method: str,
    dataset: str,
    model: str = "simple_cnn",
    clients: int | None = None,
    rounds: int = 50,
    seed: int = 42,
    no_log: bool = False,
    metric: str = "val_loss_ema",
    epochs: int | None = None,
    **config_kwargs: Any,
) -> ExperimentConfig:
    """Resolve dataset defaults once; trials apply their parameters with ``dataclasses.replace``."""
    steps = {"epochs": epochs or rounds} if method == "vrex" else {"rounds": rounds}
    return ExperimentConfig(
        method=method,  # type: ignore[arg-type]
        dataset=dataset,  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
        num_clients=clients,
        seed=seed,
        no_log=no_log,
        model_selection_metric=metric,  # type: ignore[arg-type]
        **steps,
        **config_kwargs,
    )


def _group_suffix(cfg: ExperimentConfig, fixed: dict[str, Any] | None = None) -> str:
    suffix = f"-{cfg.skew_mode}" if cfg.skew_mode != "unidirectional" else ""
    variant = config_variant(cfg, fixed)
    return suffix + (f"-{cfg.test_domain}" if cfg.test_domain else "") + (f"-{variant}" if variant else "")


def _best_config_path(base: ExperimentConfig, fixed: dict[str, Any] | None = None) -> Path:
    return best_config_path(base.dataset, base.test_domain, config_variant(base, fixed), base.skew_mode)


def sweep_wandb_ids(
    method: str,
    base: ExperimentConfig,
    trial_number: int,
    learning_rate: float,
    fixed: dict[str, Any] | None = None,
    wandb_group: str | None = None,
) -> dict[str, Any]:
    """W&B group / name / tags of a sweep trial; ``wandb_group`` puts every study of a campaign in one group."""
    if wandb_group is None:
        return {
            "wandb_group": f"{method}-sweep-{base.dataset}{_group_suffix(base, fixed)}",
            "wandb_name": f"trial_{trial_number}_lr_{learning_rate:.2e}",
            "wandb_tags": ["sweep", method, base.dataset, f"trial_{trial_number}"],
        }
    domain = base.test_domain or "default"
    return {
        "wandb_group": wandb_group,
        "wandb_name": f"sweep_{method}_{domain}_trial_{trial_number}",
        "wandb_tags": ["sweep", method, base.dataset, f"test_{domain}", f"trial_{trial_number}"],
    }


def make_objective(
    method: str,
    dataset: str = "irm_prob_colored_mnist",
    two_stage: bool = False,
    fixed_params: dict[str, Any] | None = None,
    wandb_group: str | None = None,
    **base_kwargs: Any,
) -> Callable[[optuna.Trial], float]:
    """Optuna objective training one configuration per trial and returning the validation metric."""
    base = base_config(method, dataset, **base_kwargs)
    metric = base.model_selection_metric

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(method, trial, two_stage, fixed_params, dataset)
        config = dataclasses.replace(
            base,
            **params,
            **sweep_wandb_ids(method, base, trial.number, params["learning_rate"], fixed_params, wandb_group),
        )

        def eval_callback(step: int, metrics: dict[str, Any]) -> None:
            val_metric = metrics.get(metric, metrics.get("val_loss_ema", metrics.get("val_loss", float("inf"))))
            if not np.isfinite(val_metric) or val_metric > 1e4:
                raise optuna.TrialPruned()
            trial.report(val_metric, step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        logger = None if base.no_log else WandbLogger(config)
        state = "FAIL"
        try:
            results = run_training(config, logger=logger, eval_callback=eval_callback)
            value = extract_objective_value(results, metric=metric)
            trial.set_user_attr("best_round", results["best_round"])
            trial.set_user_attr("best_val_loss_ema", results.get("best_val_loss_ema"))
            trial.set_user_attr("final_loss", results["final_test_loss"])
            trial.set_user_attr("test_acc_at_best_val", results["test_acc"])
            for key in ("test_wga", "best_val_wga", "best_val_acc", "test_bal_acc", "best_val_bal_acc"):
                if results.get(key) is not None:
                    name = {"test_wga": "test_wga_at_best_val", "test_bal_acc": "test_bal_acc_at_best_val"}.get(
                        key, key
                    )
                    trial.set_user_attr(name, results[key])
            state = "COMPLETE"
            if logger is not None:
                logger.log_summary({"trial/value": value})
            return value
        except optuna.TrialPruned:
            state = "PRUNED"
            raise
        finally:
            if logger is not None:
                logger.log_summary({"trial/number": trial.number, "trial/state": state, **trial.params})
                logger.finish()

    return objective


def study_name_of(method: str, base: ExperimentConfig, fixed: dict[str, Any] | None = None) -> str:
    return build_study_name(
        "vrex-centralized" if method == "vrex" else method,
        base.dataset,
        base.num_clients or 0,
        base.total_steps,
        skew_mode=base.skew_mode,
        batch_size=base.batch_size,
        test_domain=base.test_domain,
        variant=config_variant(base, fixed),
    )


def export_best_configs(
    methods: list[str],
    dataset: str,
    storage: str,
    output_config_file: str | None = None,
    fixed_params: dict[str, Any] | None = None,
    **base_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Write each method's best Stage-1 trial to ``configs/best_<dataset>_<test_domain>.json`` (single-stage sweeps).

    Two-stage sweeps already write their seed-verified winners; this covers e.g. PACS.
    """
    exported = {}
    for method in methods:
        base = base_config(method, dataset, **base_kwargs)
        path = output_config_file or _best_config_path(base, fixed_params)
        name = study_name_of(method, base, fixed_params)
        try:
            study = optuna.load_study(study_name=name, storage=storage)
            trial = study.best_trial
        except (KeyError, ValueError) as e:
            print(f"[{method}] no completed study '{name}' in {storage}: {e}")
            continue
        best = complete_params(method, dict(trial.params), fixed_params, dataset)
        if base.val_source == "test_env":  # IRM / V-REx: the round is a hyperparameter, chosen once with the others
            best["epochs" if method == "vrex" else "rounds"] = trial.user_attrs["best_round"]
            # Seeds stop at best_round but must follow the sweep run's learning-rate schedule.
            best["lr_decay_rounds"] = base.lr_horizon
        print(f"[{method}] {name}: trial {trial.number} {base.model_selection_metric}={trial.value:.4f} -> {best}")
        update_best_config_file(path, method, best)
        exported[method] = best
    return exported


def run_sweep(
    method: str,
    dataset: str = "irm_prob_colored_mnist",
    n_trials: int | None = None,
    storage: str | None = DEFAULT_STORAGE,
    direction: str | None = None,
    two_stage: bool | None = None,
    stage2_seeds: int = 3,
    stage2_top_k: int = 5,
    output_config_file: str | None = None,
    pruner: str | None = None,
    fixed_params: dict[str, Any] | None = None,
    sobol_trials: int = 0,
    wandb_group: str | None = None,
    resume: bool = False,
    **base_kwargs: Any,
) -> optuna.Study:
    """Run a Stage-1 Optuna sweep, then (two-stage mode) verify the top configs across seeds.

    The first ``sobol_trials`` trials of the study use a Sobol sampler; the rest of this call's ``n_trials`` use TPE,
    which models every earlier trial. Rerunning a study that already has them only adds TPE trials.
    With ``resume``, finished (complete or pruned) trials count towards ``n_trials``, so a rerun tops the study up
    instead of adding ``n_trials`` more; failed trials are retried.
    """
    is_two_stage = dataset in TWO_STAGE_DATASETS if two_stage is None else two_stage
    base = base_config(method, dataset, **base_kwargs)
    metric = base.model_selection_metric
    resolved_direction = direction or get_metric_direction(metric)
    steps = base.total_steps
    study_name = study_name_of(method, base, fixed_params)
    # Fixed values are not search dimensions (the optimizer only is in the full space).
    d = search_space(method, dataset).dims[0 if is_two_stage else 1] - sum(
        k == "learning_rate" or (k == "optimizer" and not is_two_stage) for k in fixed_params or {}
    )

    sampler = get_tpe_sampler(d=d, seed=base.seed, n_startup_trials=10) if dataset in TPE_DATASETS else None
    # pruner=None keeps the per-mode default: no pruning for two-stage sweeps, Hyperband for single-stage ones.
    if is_two_stage:
        active_pruner = get_camelyon_pruner(rounds=steps, pruner_type=pruner or "nop")
        sampler = sampler or get_camelyon_sampler(d=d, seed=base.seed)
        effective_trials = n_trials if n_trials is not None else 9 * d
    else:
        if pruner in (None, "hyperband"):
            active_pruner = optuna.pruners.HyperbandPruner(min_resource=min(6, steps), max_resource=steps)
        else:
            active_pruner = get_camelyon_pruner(rounds=steps, pruner_type=pruner)
        effective_trials = n_trials if n_trials is not None else 20

    study = create_study_with_retry(
        study_name=study_name,
        storage=storage,
        pruner=active_pruner,
        sampler=sampler,
        direction=resolved_direction,
    )
    if resume:
        finished = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)))
        effective_trials = max(0, effective_trials - finished)
        print(f"[{method}] {study_name}: {finished} finished trials, running {effective_trials} more")
    objective = make_objective(
        method, dataset, two_stage=is_two_stage, fixed_params=fixed_params, wandb_group=wandb_group, **base_kwargs
    )
    sobol_left = min(max(0, sobol_trials - len(study.trials)), effective_trials)
    if sobol_left:
        model_sampler = study.sampler
        study.sampler = get_sobol_sampler(seed=base.seed)
        study.optimize(objective, n_trials=sobol_left)
        study.sampler = model_sampler
    if effective_trials > sobol_left:
        study.optimize(objective, n_trials=effective_trials - sobol_left)
    print(f"{method} Stage 1 finished! Best trial metric: {study.best_trial.value:.4f}")
    print(f"Best parameters (Stage 1): {study.best_trial.params}")

    if is_two_stage:

        def make_cfg(params: dict[str, Any], s: int) -> ExperimentConfig:
            return dataclasses.replace(
                base,
                **complete_params(method, params, fixed_params, dataset),
                seed=s,
                wandb_group=wandb_group or f"{method}-stage2-{dataset}{_group_suffix(base, fixed_params)}",
                wandb_name=f"stage2_{method}_{base.test_domain}_seed_{s}" if wandb_group else f"stage2_seed_{s}",
                wandb_tags=["sweep_stage2", method, dataset, f"seed_{s}"],
            )

        stage2 = run_stage2_verification(
            study=study,
            make_config_fn=make_cfg,
            train_fn=lambda cfg: run_training(cfg, logger=None),
            base_seed=base.seed,
            top_k=stage2_top_k,
            n_seeds=stage2_seeds,
            metric=metric,
            direction=resolved_direction,
        )
        best = complete_params(method, dict(stage2["best_params"]), fixed_params, dataset)
        if method == "vrex":
            best["epochs"] = steps
        update_best_config_file(output_config_file or _best_config_path(base, fixed_params), method, best)

    return study


def build_parser(multi: bool = False) -> argparse.ArgumentParser:
    """Sweep CLI; ``multi=True`` takes comma-separated ``--methods`` / ``--datasets`` instead."""
    parser = argparse.ArgumentParser(description="Optuna hyperparameter sweep")
    if multi:
        parser.add_argument("--methods", type=str, default=",".join(SEARCH_SPACES))
        parser.add_argument("--datasets", type=str, required=True)
    else:
        parser.add_argument("--method", type=str, required=True, choices=sorted(SEARCH_SPACES))
        parser.add_argument("--dataset", type=str, default="irm_prob_colored_mnist")
    parser.add_argument("--model", type=str, default=None, help="Default: per dataset (resnet18 for PACS/VLCS/ISIC)")
    parser.add_argument("--clients", type=int, default=None, help="Default: dataset-specific (e.g. 3 for PACS)")
    parser.add_argument("--rounds", type=int, default=50, help="Communication rounds (epochs for vrex)")
    parser.add_argument("--epochs", type=int, default=None, help="Alias of --rounds for vrex")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--rounds-per-step", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument(
        "--sobol-trials",
        type=int,
        default=0,
        help="Explore with this many Sobol trials before TPE; they count towards --n-trials (default: TPE only)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--skew-mode", type=str, default="unidirectional")
    add_benchmark_args(parser)
    parser.add_argument("--fixed-lr", type=float, default=None, help="Hold the learning rate fixed (not swept)")
    parser.add_argument(
        "--fixed-optimizer", type=str, default=None, choices=["adam", "sgd"], help="Hold the optimizer fixed"
    )
    parser.add_argument("--storage", type=str, default=DEFAULT_STORAGE)
    parser.add_argument("--metric", type=str, default="val_loss_ema")
    parser.add_argument("--direction", type=str, default=None, choices=["minimize", "maximize"])
    parser.add_argument("--two-stage", dest="two_stage", action="store_true", default=None)
    parser.add_argument("--no-two-stage", dest="two_stage", action="store_false", default=None)
    parser.add_argument("--stage2-seeds", type=int, default=3)
    parser.add_argument("--stage2-top-k", type=int, default=5)
    parser.add_argument("--output-config-file", type=str, default=None)
    parser.add_argument(
        "--pruner",
        type=str,
        default=None,
        choices=["nop", "median", "hyperband"],
        help="Default: hyperband for single-stage sweeps, nop for two-stage",
    )
    parser.add_argument("--test-domain", type=str, default=None)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--norm-type", type=str, default="batch_norm", choices=["batch_norm", "group_norm"])
    parser.add_argument("--freeze-bn", action="store_true")
    parser.add_argument(
        "--augmentation", type=str, default="auto", choices=["auto", "none", "domainbed", "flamby_isic"]
    )
    parser.add_argument("--precision", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--data-workers", type=int, default=0)
    parser.add_argument("--data-threads", type=int, default=4)
    parser.add_argument("--data-prefetch", type=int, default=4)
    parser.add_argument("--max-samples-eval", type=int, default=None)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument(
        "--wandb-group", type=str, default=None, help="Log every trial to this W&B group (default: one per study)"
    )
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project (default: the config's)")
    parser.add_argument(
        "--resume", action="store_true", help="Count finished trials towards --n-trials (top the study up)"
    )
    return parser


def run_from_args(args: argparse.Namespace, method: str, dataset: str) -> optuna.Study:
    return run_sweep(
        method=method,
        dataset=dataset,
        n_trials=args.n_trials,
        storage=args.storage,
        direction=args.direction,
        two_stage=args.two_stage,
        stage2_seeds=args.stage2_seeds,
        stage2_top_k=args.stage2_top_k,
        output_config_file=args.output_config_file,
        pruner=args.pruner,
        fixed_params=fixed_params_of(args),
        sobol_trials=args.sobol_trials,
        wandb_group=args.wandb_group,
        resume=args.resume,
        **({"wandb_project": args.wandb_project} if args.wandb_project else {}),
        model=args.model or "simple_cnn",
        clients=args.clients,
        rounds=args.epochs or args.rounds,
        seed=args.seed,
        no_log=args.no_log,
        metric=args.metric,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        eval_every=args.eval_every,
        rounds_per_step=args.rounds_per_step,
        data_dir=args.data_dir,
        skew_mode=args.skew_mode,
        **benchmark_kwargs(args),
        test_domain=args.test_domain,
        pretrained=args.pretrained,
        norm_type=args.norm_type,
        freeze_bn=args.freeze_bn,
        augmentation=args.augmentation,
        precision=args.precision,
        data_workers=args.data_workers,
        data_threads=args.data_threads,
        data_prefetch=args.data_prefetch,
        max_samples_eval=args.max_samples_eval,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_from_args(args, args.method, args.dataset)


if __name__ == "__main__":
    main()
