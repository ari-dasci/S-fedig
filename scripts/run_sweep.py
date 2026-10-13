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
            "synthetic",
        ],
    )
    parser.add_argument("--model", type=str, default="simple_cnn", choices=["simple_cnn", "resnet18"])
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--n-trials", type=int, default=20)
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
    parser.add_argument("--no-log", action="store_true")

    args = parser.parse_args()

    if args.method == "fedig":
        run_fedig_sweep(
            dataset=args.dataset,
            model=args.model,
            clients=args.clients,
            rounds=args.rounds,
            n_trials=args.n_trials,
            seed=args.seed,
            data_dir=args.data_dir,
            skew_mode=args.skew_mode,
            storage=args.storage,
            no_log=args.no_log,
        )
    elif args.method == "fedavg":
        run_fedavg_sweep(
            dataset=args.dataset,
            model=args.model,
            clients=args.clients,
            rounds=args.rounds,
            n_trials=args.n_trials,
            seed=args.seed,
            data_dir=args.data_dir,
            skew_mode=args.skew_mode,
            storage=args.storage,
            no_log=args.no_log,
        )
    elif args.method == "fedsr":
        run_fedsr_sweep(
            dataset=args.dataset,
            model=args.model,
            clients=args.clients,
            rounds=args.rounds,
            n_trials=args.n_trials,
            seed=args.seed,
            data_dir=args.data_dir,
            skew_mode=args.skew_mode,
            storage=args.storage,
            no_log=args.no_log,
        )
    elif args.method == "fediir":
        run_fediir_sweep(
            dataset=args.dataset,
            model=args.model,
            clients=args.clients,
            rounds=args.rounds,
            n_trials=args.n_trials,
            seed=args.seed,
            data_dir=args.data_dir,
            skew_mode=args.skew_mode,
            storage=args.storage,
            no_log=args.no_log,
        )
    elif args.method == "vrex":
        run_vrex_sweep(
            dataset=args.dataset,
            model=args.model,
            clients=args.clients,
            epochs=args.rounds,
            n_trials=args.n_trials,
            seed=args.seed,
            data_dir=args.data_dir,
            skew_mode=args.skew_mode,
            storage=args.storage,
            no_log=args.no_log,
        )


if __name__ == "__main__":
    main()
