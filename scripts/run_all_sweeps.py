"""Batch runner to execute hyperparameter sweeps across all methods and datasets."""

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

ALL_DATASETS = [
    "pacs",
    "vlcs",
    "waterbirds",
    "camelyon17",
    "fed_isic2019",
    "irm_prob_colored_mnist",
]

ALL_METHODS = [
    "fedig",
    "fedavg",
    "fedsr",
    "fediir",
    "vrex",
]

SWEEP_DISPATCH = {
    "fedig": run_fedig_sweep,
    "fedavg": run_fedavg_sweep,
    "fedsr": run_fedsr_sweep,
    "fediir": run_fediir_sweep,
    "vrex": run_vrex_sweep,
}


def main():
    parser = argparse.ArgumentParser(description="Run all Optuna hyperparameter sweeps")
    parser.add_argument(
        "--methods",
        type=str,
        default=",".join(ALL_METHODS),
        help="Comma-separated list of methods to sweep",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(ALL_DATASETS),
        help="Comma-separated list of datasets to sweep",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["simple_cnn", "resnet18", "efficientnet_b0", "efficientnet"],
        help="Backbone model (default: auto-selected by dataset)",
    )
    parser.add_argument(
        "--test-domain",
        type=str,
        default=None,
        help="Held-out domain/center for testing (default: 'cartoon' for PACS, '5' for fed_isic2019)",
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
    parser.add_argument("--clients", type=int, default=3, help="Number of federated clients")
    parser.add_argument("--rounds", type=int, default=50, help="Rounds / epochs per trial")
    parser.add_argument("--batch-size", type=int, default=64, help="Minibatch size per client")
    parser.add_argument("--eval-batch-size", type=int, default=256, help="Evaluation minibatch size")
    parser.add_argument("--eval-every", type=int, default=2, help="Evaluate every N rounds")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of Optuna trials per sweep")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--storage", type=str, default="sqlite:///optuna.db", help="Optuna storage URI (default: sqlite:///optuna.db)"
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Root dataset storage directory")
    parser.add_argument(
        "--skew-mode",
        type=str,
        default="unidirectional",
        choices=["unidirectional", "bidirectional", "extreme"],
        help="Client correlation skew mode for Waterbirds (unidirectional, bidirectional, extreme)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="bfloat16",
        choices=["float32", "bfloat16"],
        help="Compute precision: 'bfloat16' for Tensor Cores or 'float32'",
    )
    parser.add_argument(
        "--data-workers",
        "--workers",
        type=int,
        default=0,
        help="Grain multi-process workers (0 = in-process)",
    )
    parser.add_argument(
        "--data-threads",
        "--threads",
        type=int,
        default=8,
        help="Async background threads for Grain prefetching and parallel PNG decoding",
    )
    parser.add_argument(
        "--data-prefetch",
        "--prefetch",
        type=int,
        default=4,
        help="H2D device prefetch queue buffer depth",
    )
    parser.add_argument(
        "--max-samples-eval",
        type=int,
        default=None,
        help="Cap evaluation split size (e.g. 5000) to eliminate evaluation bottlenecks during sweeps",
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
        help="Custom output path to save verified best configuration JSON",
    )
    parser.add_argument(
        "--pruner",
        type=str,
        default="nop",
        choices=["nop", "median", "hyperband"],
        help="Stage 1 pruner type: 'nop' (default, disables aggressive pruning), 'median', 'hyperband'",
    )
    parser.add_argument("--no-log", action="store_true", help="Disable W&B logging")

    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    print("============================================================")
    print(" FedIG Master Sweep Runner")
    print(f" Methods:   {methods}")
    print(f" Datasets:  {datasets}")
    print(f" Skew Mode: {args.skew_mode}")
    print(f" Model:     {args.model} | Clients: {args.clients} | Rounds: {args.rounds} | Batch Size: {args.batch_size}")
    print(
        f" Precision: {args.precision} | Workers: {args.data_workers} | Threads: {args.data_threads} | Prefetch: {args.data_prefetch}"
    )
    print(f" Metric:    {args.metric} | Direction: {args.direction or 'auto'}")
    if args.max_samples_eval:
        print(f" Eval Cap:  {args.max_samples_eval} samples per split")
    print(f" Trials:    {args.n_trials} per sweep")
    print(f" Two-Stage: {args.two_stage if args.two_stage is not None else 'auto (camelyon17)'}")
    print("============================================================")

    for d in datasets:
        n_clients = args.clients
        if d == "pacs" and n_clients < 3:
            n_clients = 3
        elif d == "fed_isic2019" and n_clients < 4:
            n_clients = 4

        test_domain = args.test_domain
        if test_domain is None:
            if d == "pacs":
                test_domain = "cartoon"
            elif d == "fed_isic2019":
                test_domain = "5"

        model = args.model
        if model is None:
            if d in ("fed_isic2019", "pacs", "vlcs"):
                model = "resnet18"
            else:
                model = "simple_cnn"

        batch_size = args.batch_size
        if d == "fed_isic2019" and batch_size == 64:
            batch_size = 16
        elif d == "pacs" and batch_size == 64:
            batch_size = 32

        eval_batch_size = args.eval_batch_size
        if d in ("fed_isic2019", "pacs") and eval_batch_size == 256:
            eval_batch_size = 64

        for m in methods:
            if m not in SWEEP_DISPATCH:
                print(f"Warning: Unknown method '{m}', skipping.")
                continue

            print(f"\n>>> Starting sweep for method={m}, dataset={d} (skew={args.skew_mode})...")
            sweep_fn = SWEEP_DISPATCH[m]
            try:
                out_cfg = args.output_config_file or f"configs/best_{d}.json"
                sweep_kwargs = {
                    "dataset": d,
                    "model": model,
                    "clients": n_clients,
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
                    "output_config_file": out_cfg,
                    "pruner": args.pruner,
                    "test_domain": test_domain,
                    "val_source": args.val_source,
                    "pretrained": args.pretrained,
                }
                if m == "vrex":
                    sweep_kwargs["epochs"] = args.rounds
                else:
                    sweep_kwargs["rounds"] = args.rounds

                sweep_fn(**sweep_kwargs)
            except Exception as e:
                print(f"Error during sweep {m} on {d}: {e}", file=sys.stderr)
                continue

    print("\nAll requested sweeps have finished.")


if __name__ == "__main__":
    main()
