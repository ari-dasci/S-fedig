"""Run multiple seeds for best configurations across methods and datasets."""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

# Ensure fedig root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.cli import add_benchmark_args, benchmark_kwargs
from fedig.config import DEFAULT_TEST_DOMAIN, DOMAINBED_DATASETS, DOMAINBED_NUM_DOMAINS, ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.runner import run_training
from sweeps.common import best_config_path, config_variant
from sweeps.sweep import fixed_params_of

# Default tuned hyperparameters matching the paper findings
DEFAULT_BEST_CONFIGS = {
    "fedig": {
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "mu": 0.05,
        "lambda_min": -10.0,
        "beta": 0.5,
        "use_projection": True,
    },
    "fedavg": {
        "optimizer": "adam",
        "learning_rate": 1e-4,
    },
    "fedsr": {
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "l2r_coeff": 1e-2,
        "cmi_coeff": 5e-4,
        "z_dim": 128,
    },
    "fediir": {
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "gamma": 1.0,
    },
    "vrex": {
        "optimizer": "adam",
        "learning_rate": 1e-4,
        "variance_weight": 1.0,
    },
}


def _model_of(args: argparse.Namespace, dataset: str) -> str:
    """--model, else ResNet-50 for CelebA / Spawrious, the MLP head for CivilComments, the small CNN for Colored MNIST
    (the sweeps' default) and ResNet-18 otherwise."""
    return args.model or {
        "celeba": "resnet50",
        "spawrious": "resnet50",
        "civil_comments": "mlp",
        "irm_prob_colored_mnist": "simple_cnn",
        "prob_colored_mnist": "simple_cnn",
    }.get(dataset, "resnet18")


def _variant_probe(args: argparse.Namespace, dataset: str, test_domain: str | None) -> ExperimentConfig:
    """Config carrying the settings that name the tuned-config file (see ``sweeps.common.config_variant``)."""
    kwargs: dict[str, Any] = dict(
        dataset=dataset,
        test_domain=test_domain,
        model=_model_of(args, dataset),
        # The run's length, so schedule options (e.g. --warmup-rounds) validate against it, not the default 100.
        rounds=args.rounds,
        epochs=args.rounds,
        **benchmark_kwargs(args),
    )
    if args.metric is not None:
        kwargs["model_selection_metric"] = args.metric
    return ExperimentConfig(**kwargs)


def seed_wandb_ids(
    method: str, dataset: str, test_domain: str | None, model: str, variant: str, seed: int, group: str | None
) -> dict[str, Any]:
    """W&B group / name / tags of a seed run; ``group`` puts every run of a campaign in one group."""
    tags = ["best_config", method, dataset, f"test_{test_domain}", f"seed_{seed}"]
    if group is None:
        return {
            "wandb_group": f"{method}_{dataset}_{test_domain}_{model}{variant}",
            "wandb_name": f"{method}_{dataset}_{test_domain}_seed_{seed}",
            "wandb_tags": tags,
        }
    return {
        "wandb_group": group,
        "wandb_name": f"seed_{method}_{test_domain}_seed_{seed}",
        "wandb_tags": ["seed", *tags],
    }


def _tuned_params(
    args: argparse.Namespace, defaults: dict[str, Any], method: str, dataset: str, test_domain: str | None
) -> dict[str, Any]:
    """Tuned hyperparameters from --config-file, else configs/best_<dataset>_<test>.json.

    There is deliberately no dataset-level fallback: hyperparameters are tuned per held-out domain, so a
    config tuned for another test domain is never used silently.
    """
    if args.config_file:
        candidates = [Path(args.config_file)]
    else:
        probe = _variant_probe(args, dataset, test_domain)
        variant = config_variant(probe, fixed_params_of(args))
        candidates = [best_config_path(dataset, test_domain, variant, args.skew_mode)]
    for path in candidates:
        if path.is_file():
            configs = json.loads(path.read_text())
            if method in configs:
                print(f"  Loading {method} config from {path}")
                return configs[method]
    if not args.allow_defaults:
        sys.exit(
            f"No tuned config for method={method} dataset={dataset} test={test_domain} (looked in "
            f"{', '.join(map(str, candidates))}). Run scripts/export_best_configs.py first, "
            "or pass --allow-defaults to use untuned values."
        )
    return defaults.get(method, {})


def _reported_metrics(config: ExperimentConfig, results: dict[str, Any]) -> dict[str, Any]:
    """Test metrics to report. Under ``val_source="test_env"`` the sweep already chose the round (the IRM / V-REx
    protocol), so each seed reports its last evaluation instead of choosing a checkpoint on its own test accuracy."""
    if config.val_source == "test_env":
        return {
            "test_acc": results["final_test_acc"],
            "test_bal_acc": results["final_test_bal_acc"],
            "test_wga": results.get("final_test_wga"),
            "env_accs": [results["final_group_accs"][k] for k in (0, 1)],
        }
    return {
        "test_acc": results["test_acc"],
        "test_bal_acc": results["test_bal_acc"],
        "test_wga": results.get("test_wga"),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate best hyperparameter configs over multiple seeds")
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help="Path to JSON file containing best hyperparameters per method",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="fedig,fedavg,fedsr,fediir,vrex",
        help="Comma-separated methods to evaluate",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="pacs,vlcs,waterbirds,irm_prob_colored_mnist",
        help="Comma-separated datasets to evaluate",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["simple_cnn", "resnet18", "resnet50", "resnet50_v1", "efficientnet_b0", "efficientnet", "mlp"],
        help="Backbone architecture",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated list of integer seeds",
    )
    parser.add_argument(
        "--clients", type=int, default=None, help="Number of clients (default: per dataset, as in the sweeps)"
    )
    parser.add_argument("--rounds", type=int, default=200, help="Communication rounds / epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation minibatch size")
    parser.add_argument("--eval-every", type=int, default=5, help="Evaluate every N rounds")
    parser.add_argument("--rounds-per-step", type=int, default=None, help="Rounds fused per jitted call")
    parser.add_argument("--pretrained", action="store_true", help="ImageNet-pretrained backbone")
    parser.add_argument("--norm-type", type=str, default="batch_norm", choices=["batch_norm", "group_norm"])
    parser.add_argument("--freeze-bn", action="store_true")
    parser.add_argument(
        "--augmentation", type=str, default="auto", choices=["auto", "none", "domainbed", "flamby_isic"]
    )
    parser.add_argument(
        "--metric",
        type=str,
        default=None,
        choices=["val_loss_ema", "val_loss", "val_acc", "val_wga", "val_bal_acc"],
        help="Model selection metric (default: per dataset, val_acc for PACS, val_loss_ema for Fed-ISIC2019)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Computation precision (default: bfloat16)",
    )
    parser.add_argument("--data-workers", type=int, default=0, help="Grain worker processes (default: 0)")
    parser.add_argument("--data-threads", type=int, default=8, help="Background I/O reader threads (default: 8)")
    parser.add_argument("--data-prefetch", type=int, default=4, help="Device prefetch queue depth (default: 4)")
    parser.add_argument(
        "--max-samples-eval",
        type=int,
        default=None,
        help="Optional cap on evaluation samples (e.g. 5000)",
    )
    parser.add_argument(
        "--skew-mode",
        type=str,
        default="unidirectional",
        choices=["unidirectional", "bidirectional", "extreme", "groups"],
        help="Client correlation skew mode for Waterbirds / CelebA / Spawrious beta_skew",
    )
    add_benchmark_args(parser)
    parser.add_argument("--fixed-lr", type=float, default=None, help="Learning rate held fixed in the sweep")
    parser.add_argument(
        "--fixed-optimizer", type=str, default=None, choices=["adam", "sgd"], help="Optimizer held fixed in the sweep"
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default=None,
        help="Held-out domain(s), comma-separated, e.g. 0,1,2,3,4,5 for Fed-ISIC2019 (default: cartoon / 5)",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Root dataset storage directory")
    parser.add_argument("--wandb-project", type=str, default="fedig-best-configs", help="W&B project name")
    parser.add_argument(
        "--wandb-group",
        type=str,
        default=None,
        help="Log every run to this W&B group (default: one per method, dataset and test domain)",
    )
    parser.add_argument("--no-log", action="store_true", help="Disable W&B logging")
    parser.add_argument(
        "--allow-defaults",
        action="store_true",
        help="Fall back to the built-in untuned hyperparameters when no tuned config exists (otherwise an error)",
    )

    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    best_configs = DEFAULT_BEST_CONFIGS

    print("============================================================")
    print(" FedIG Best Configs Multi-Seed Runner")
    print(f" Methods:   {methods}")
    print(f" Datasets:  {datasets}")
    print(f" Seeds:     {seeds}")
    print(f" Model:     {args.model or 'per dataset'} | Rounds: {args.rounds}")
    print(f" Precision: {args.precision} | Batch: {args.batch_size} (Eval: {args.eval_batch_size})")
    print("============================================================")

    summary_records: list[dict[str, Any]] = []
    failed_runs = 0

    for d in datasets:
        n_clients = args.clients
        if n_clients is None:
            pass
        elif d in DOMAINBED_DATASETS and n_clients < DOMAINBED_NUM_DOMAINS[d] - 1:
            n_clients = DOMAINBED_NUM_DOMAINS[d] - 1
        elif d == "fed_isic2019" and n_clients < 5:
            n_clients = 5
        default_domain = DEFAULT_TEST_DOMAIN.get(d)
        test_domains = [t.strip() for t in args.test_domain.split(",")] if args.test_domain else [default_domain]
        model = _model_of(args, d)
        if (d in DOMAINBED_DATASETS or d == "fed_isic2019") and model == "simple_cnn":
            model = "resnet18"

        batch_size = args.batch_size
        if d == "fed_isic2019" and batch_size == 64:
            batch_size = 16
        elif d in DOMAINBED_DATASETS and batch_size == 64:
            batch_size = 32

        eval_batch_size = args.eval_batch_size
        if (d in DOMAINBED_DATASETS or d == "fed_isic2019") and eval_batch_size == 256:
            eval_batch_size = 64

        for m, test_domain in itertools.product(methods, test_domains):
            m_params = _tuned_params(args, best_configs, m, d, test_domain)
            probe = _variant_probe(args, d, test_domain)
            name = config_variant(probe, fixed_params_of(args))
            variant = f"_{name}" if name else ""
            print(f"\n>>> Running evaluation: method={m}, dataset={d}, test={test_domain} across seeds {seeds}...")
            print(f"  {m} hyperparameters: {m_params}")

            for s in seeds:
                cfg_kwargs = {
                    "method": m,
                    "model": model,
                    "dataset": d,
                    "num_clients": n_clients,
                    "test_domain": test_domain,
                    "rounds": args.rounds,
                    "batch_size": batch_size,
                    "eval_batch_size": eval_batch_size,
                    "eval_every": args.eval_every,
                    "rounds_per_step": args.rounds_per_step,
                    "pretrained": args.pretrained,
                    "norm_type": args.norm_type,
                    "freeze_bn": args.freeze_bn,
                    "augmentation": args.augmentation,
                    "precision": args.precision,
                    "data_workers": args.data_workers,
                    "data_threads": args.data_threads,
                    "data_prefetch": args.data_prefetch,
                    "max_samples_eval": args.max_samples_eval,
                    "seed": s,
                    "data_dir": args.data_dir,
                    "skew_mode": args.skew_mode,
                    **benchmark_kwargs(args),
                    "no_log": args.no_log,
                    "wandb_project": args.wandb_project,
                    **seed_wandb_ids(m, d, test_domain, model, variant, s, args.wandb_group),
                }
                if args.metric is not None:
                    cfg_kwargs["model_selection_metric"] = args.metric
                # Apply method-specific tuned hyperparameters
                cfg_kwargs.update(m_params)
                cfg_kwargs.update(fixed_params_of(args))
                steps = args.rounds
                if args.val_source == "test_env":  # the round chosen by the sweep (see export_best_configs)
                    steps = m_params.get("epochs" if m == "vrex" else "rounds", args.rounds)
                cfg_kwargs["rounds"] = steps
                if m == "vrex":
                    cfg_kwargs["epochs"] = steps
                config = ExperimentConfig(**cfg_kwargs)

                logger = WandbLogger(config) if not config.no_log else None
                try:
                    results = run_training(config, logger=logger)

                    reported = _reported_metrics(config, results)
                    test_wga = reported["test_wga"]
                    wga_str = f" | Test WGA = {test_wga:.4f}" if test_wga is not None else ""
                    val_wga = results.get("best_val_wga")
                    val_wga_str = f" (Val WGA = {val_wga:.4f})" if val_wga is not None else ""
                    at = "last eval" if config.val_source == "test_env" else "best val"
                    print(
                        f"  [Seed {s}] Finished: Val Acc = {results['best_val_acc']:.4f}{val_wga_str} | "
                        f"Test Acc @ {at} = {reported['test_acc']:.4f}{wga_str} | "
                        f"Test Bal Acc @ {at} = {reported['test_bal_acc']:.4f}"
                    )
                    summary_records.append(
                        {"method": m, "dataset": d, "test_domain": test_domain, "seed": s, **reported}
                    )
                except Exception as e:
                    failed_runs += 1
                    print(f"  [Seed {s}] Error: {e}", file=sys.stderr)
                finally:
                    if logger is not None:
                        logger.finish()

    print("\n============================================================")
    print(" Evaluation Summary Across Seeds")
    print("============================================================")
    for r in summary_records:
        wga_str = f" | Test WGA: {r['test_wga']:.4f}" if r.get("test_wga") is not None else ""
        env_str = " | Env Accs: " + ", ".join(f"{a:.4f}" for a in r["env_accs"]) if "env_accs" in r else ""
        print(
            f"  {r['method']:<10} | {r['dataset']:<14} | test {r['test_domain']!s:<10} | Seed {r['seed']} | "
            f"Test Acc: {r['test_acc']:.4f} | Test Bal Acc: {r['test_bal_acc']:.4f}{wga_str}{env_str}"
        )
    if failed_runs:
        sys.exit(f"{failed_runs} seed run(s) failed")


if __name__ == "__main__":
    main()
