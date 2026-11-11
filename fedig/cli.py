"""Command-line entry point shared by ``scripts/run_federated.py`` and ``scripts/run_centralized.py``."""

import argparse
import typing
from typing import Any

from fedig.config import ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.runner import run_training


def _choices(field: str) -> list[str]:
    return list(typing.get_args(typing.get_type_hints(ExperimentConfig)[field]))


# Options shared by every entry point (runner, sweeps, export, best-config seeds): add new ones here and to
# ExperimentConfig only. Those that change the experiment also name its studies (sweeps.common.config_variant).
BENCHMARK_FIELDS = (
    "input_mode",
    "env_partition",
    "val_source",
    "test_holdout_fraction",
    "label_noise",
    "remat",
    "lr_schedule",
    "warmup_rounds",
    "lr_decay_rounds",
    "grad_clip_norm",
    "penalty_anneal_rounds",
)


def add_benchmark_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Shared data / training-schedule options (:data:`BENCHMARK_FIELDS`), read back with :func:`benchmark_kwargs`."""
    p.add_argument(
        "--input-mode",
        type=str,
        default="auto",
        choices=_choices("input_mode"),
        help="CelebA/Spawrious; PACS/VLCS/Covid-CXR: 'embeddings' = frozen ResNet-18 + MLP head",
    )
    p.add_argument("--env-partition", type=str, default="official", choices=_choices("env_partition"))
    p.add_argument(
        "--val-source",
        type=str,
        default="train_domain",
        choices=_choices("val_source"),
        help="Spawrious: test_holdout; Colored MNIST: test_env (select on min(env 0, env 1, test), as IRM / V-REx)",
    )
    p.add_argument("--test-holdout-fraction", type=float, default=0.05)
    p.add_argument("--label-noise", type=float, default=0.0, help="Spawrious: fraction of training labels flipped")
    p.add_argument("--remat", action="store_true", help="Rematerialize ResNet stages to save memory")
    p.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=_choices("lr_schedule"),
        help="cosine: decay to 0 over --lr-decay-rounds; constant: the schedule of runs tuned before Nov 2026",
    )
    p.add_argument("--warmup-rounds", type=int, default=0, help="Linear learning-rate warmup from 0")
    p.add_argument(
        "--lr-decay-rounds", type=int, default=None, help="Learning-rate schedule horizon (default: all rounds)"
    )
    p.add_argument("--grad-clip-norm", type=float, default=None, help="Clip the aggregated gradient's global norm")
    p.add_argument(
        "--penalty-anneal-rounds",
        type=int,
        default=0,
        help="FedIG / V-REx: train without the penalty (uniform weights / weight 1) for this many rounds",
    )
    return p


def benchmark_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """:class:`ExperimentConfig` keyword arguments for the options added by :func:`add_benchmark_args`."""
    return {f: getattr(args, f) for f in BENCHMARK_FIELDS}


def build_parser(methods: list[str] | None = None) -> argparse.ArgumentParser:
    methods = methods or _choices("method")
    p = argparse.ArgumentParser(description="FedIG experiment runner")
    p.add_argument("--method", type=str, default=methods[0], choices=methods)
    p.add_argument("--model", type=str, default="simple_cnn", choices=_choices("model"))
    p.add_argument("--dataset", type=str, default="irm_prob_colored_mnist", choices=_choices("dataset"))
    p.add_argument("--clients", type=int, default=None, help="Clients / environments (default: per dataset)")
    p.add_argument("--test-domain", type=str, default=None, help="Held-out domain (default: per dataset)")
    p.add_argument("--rounds", type=int, default=50, help="Communication rounds")
    p.add_argument("--epochs", type=int, default=None, help="Training steps for vrex (default: --rounds)")
    p.add_argument("--rounds-per-step", type=int, default=None, help="Rounds fused per jitted call")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--samples-per-client", type=int, default=None, help="Cap training samples per client")
    p.add_argument("--max-samples-eval", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--data-workers", type=int, default=0)
    p.add_argument("--skew-mode", type=str, default="unidirectional", choices=_choices("skew_mode"))
    add_benchmark_args(p)
    p.add_argument("--precision", type=str, default="bfloat16", choices=_choices("precision"))
    p.add_argument("--pretrained", action="store_true", help="Use ImageNet pretrained weights")
    p.add_argument("--norm-type", type=str, default="batch_norm", choices=_choices("norm_type"))
    p.add_argument("--freeze-bn", action="store_true", help="Use BatchNorm running stats during training")
    p.add_argument("--augmentation", type=str, default="auto", choices=_choices("augmentation"))
    p.add_argument("--optimizer", type=str, default="adam", choices=_choices("optimizer"))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--selection-metric", type=str, default="val_acc", choices=_choices("model_selection_metric"))
    # FedIG
    p.add_argument("--mu", type=float, default=0.05)
    p.add_argument("--lambda-min", type=float, default=-10.0)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--use-projection", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--penalty-rescale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="After annealing, divide the FedIG update by its V-REx-equivalent weight (as V-REx / IRM do)",
    )
    # FedSR
    p.add_argument("--z-dim", type=int, default=128)
    p.add_argument("--l2r-coeff", type=float, default=1e-2)
    p.add_argument("--cmi-coeff", type=float, default=5e-4)
    # FedIIR
    p.add_argument("--gamma", type=float, default=1.0)
    # V-REx
    p.add_argument("--variance-weight", type=float, default=1.0)
    # Logging
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--wandb-project", type=str, default="fedig")
    p.add_argument("--wandb-group", type=str, default=None)
    p.add_argument("--wandb-name", type=str, default=None)
    return p


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        method=args.method,
        model=args.model,
        dataset=args.dataset,
        num_clients=args.clients,
        test_domain=args.test_domain,
        rounds=args.rounds,
        epochs=args.epochs or args.rounds,
        rounds_per_step=args.rounds_per_step,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        samples_per_client=args.samples_per_client,
        max_samples_eval=args.max_samples_eval,
        eval_every=args.eval_every,
        seed=args.seed,
        data_dir=args.data_dir,
        data_workers=args.data_workers,
        skew_mode=args.skew_mode,
        **benchmark_kwargs(args),
        precision=args.precision,
        pretrained=args.pretrained,
        norm_type=args.norm_type,
        freeze_bn=args.freeze_bn,
        augmentation=args.augmentation,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        model_selection_metric=args.selection_metric,
        mu=args.mu,
        lambda_min=args.lambda_min,
        beta=args.beta,
        use_projection=args.use_projection,
        penalty_rescale=args.penalty_rescale,
        z_dim=args.z_dim,
        l2r_coeff=args.l2r_coeff,
        cmi_coeff=args.cmi_coeff,
        gamma=args.gamma,
        variance_weight=args.variance_weight,
        no_log=args.no_log,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        wandb_name=args.wandb_name,
    )


def main(argv: list[str] | None = None, methods: list[str] | None = None) -> dict:
    config = config_from_args(build_parser(methods).parse_args(argv))
    logger = None if config.no_log else WandbLogger(config)
    try:
        results = run_training(config, logger=logger)
    finally:
        if logger is not None:
            logger.finish()
    print(
        f"Training complete! Best val acc: {results['best_val_acc']:.4f}, "
        f"test acc at best val: {results['test_acc']:.4f} at step {results['best_round']}"
    )
    return results
