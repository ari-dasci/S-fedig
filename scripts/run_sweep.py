"""Standalone CLI dispatcher to launch Optuna sweeps for any method."""

import argparse
import sys
from pathlib import Path

# Ensure fedig root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sweeps.fedavg_sweep import run_sweep as run_fedavg_sweep
from sweeps.fedig_sweep import run_sweep as run_fedig_sweep
from sweeps.fediir_sweep import run_sweep as run_fediir_sweep
from sweeps.fedsr_sweep import run_sweep as run_fedsr_sweep
from sweeps.vrex_sweep import run_sweep as run_vrex_sweep


def main():
    parser = argparse.ArgumentParser(description="Run Optuna Hyperparameter Sweeps")
    parser.add_argument(
        "--method",
        type=str,
        default="fedig",
        choices=["fedig", "fedavg", "fedsr", "fediir", "vrex"],
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="irm_prob_colored_mnist",
        choices=[
            "irm_prob_colored_mnist",
            "prob_colored_mnist",
            "pacs",
            "vlcs",
            "waterbirds",
            "camelyon17",
            "fed_isic2019",
            "synthetic",
        ],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "resnet18", "efficientnet_b0", "efficientnet"],
    )
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size per client")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation minibatch size")
    parser.add_argument("--eval-every", type=int, default=2, help="Evaluate every N rounds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--storage",
        type=str,
        default="sqlite:///optuna.db",
        help="SQLite DB URI for persistent multi-node sweeps (default: sqlite:///optuna.db)",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Root directory for dataset storage")
    parser.add_argument(
        "--skew-mode",
        type=str,
        default="unidirectional",
        choices=["unidirectional", "bidirectional", "extreme"],
        help="Client correlation skew mode (unidirectional, bidirectional, extreme)",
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
        "--precision",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Computation precision (default: bfloat16 for H100)",
    )
    parser.add_argument(
        "--data-workers",
        type=int,
        default=0,
        help="Number of Grain multiprocessing worker processes (default: 0)",
    )
    parser.add_argument(
        "--data-threads",
        type=int,
        default=8,
        help="Number of background reader threads for data loading (default: 8)",
    )
    parser.add_argument(
        "--data-prefetch",
        type=int,
        default=4,
        help="Asynchronous double-buffer depth (default: 4)",
    )
    parser.add_argument(
        "--max-samples-eval",
        type=int,
        default=None,
        help="Optional cap on validation and test samples (e.g. 5000) for ultra-fast sweeps",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="val_loss_ema",
        help="Validation metric to optimize (default: val_loss_ema)",
    )
    parser.add_argument(
        "--direction",
        type=str,
        default=None,
        choices=["minimize", "maximize"],
        help="Optimization direction (inferred from metric if not specified)",
    )
    parser.add_argument(
        "--two-stage",
        dest="two_stage",
        action="store_true",
        default=None,
        help="Enable Two-Stage Racing (auto-enabled for camelyon17)",
    )
    parser.add_argument(
        "--no-two-stage",
        dest="two_stage",
        action="store_false",
        default=None,
        help="Disable Two-Stage Racing",
    )
    parser.add_argument(
        "--stage2-seeds",
        type=int,
        default=3,
        help="Number of random seeds in Stage 2 verification (default: 3)",
    )
    parser.add_argument(
        "--stage2-top-k",
        type=int,
        default=5,
        help="Number of top candidate configs to verify in Stage 2 (default: 5)",
    )
    parser.add_argument(
        "--output-config-file",
        type=str,
        default=None,
        help="Output path to save verified best configuration JSON",
    )
    parser.add_argument(
        "--pruner",
        type=str,
        default="nop",
        choices=["nop", "median", "hyperband"],
        help="Stage 1 pruner type: 'nop' (default, disables aggressive pruning), 'median', 'hyperband'",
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

    sweep_common_args = {
        "dataset": args.dataset,
        "model": model,
        "clients": clients,
        "n_trials": args.n_trials,
        "seed": args.seed,
        "data_dir": args.data_dir,
        "skew_mode": args.skew_mode,
        "storage": args.storage,
        "no_log": args.no_log,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "eval_every": args.eval_every,
        "precision": args.precision,
        "data_workers": args.data_workers,
        "data_threads": args.data_threads,
        "data_prefetch": args.data_prefetch,
        "max_samples_eval": args.max_samples_eval,
        "metric": args.metric,
        "direction": args.direction,
        "two_stage": args.two_stage,
        "stage2_seeds": args.stage2_seeds,
        "stage2_top_k": args.stage2_top_k,
        "output_config_file": args.output_config_file,
        "pruner": args.pruner,
        "test_domain": test_domain,
        "val_source": args.val_source,
        "pretrained": args.pretrained,
    }

    if args.method == "fedig":
        run_fedig_sweep(
            rounds=args.rounds,
            **sweep_common_args,
        )
    elif args.method == "fedavg":
        run_fedavg_sweep(
            rounds=args.rounds,
            **sweep_common_args,
        )
    elif args.method == "fedsr":
        run_fedsr_sweep(
            rounds=args.rounds,
            **sweep_common_args,
        )
    elif args.method == "fediir":
        run_fediir_sweep(
            rounds=args.rounds,
            **sweep_common_args,
        )
    elif args.method == "vrex":
        run_vrex_sweep(
            epochs=args.rounds,
            **sweep_common_args,
        )


if __name__ == "__main__":
    main()
