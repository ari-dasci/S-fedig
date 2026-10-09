"""Evaluate algorithms across the environmental diversity spectrum on Waterbirds.

This experiment investigates how federated invariant methods (FedIG, FedIIR, FedSR)
compare against standard federated averaging (FedAvg) and centralized risk extrapolation (V-REx)
as the inter-client environmental diversity varies across three distinct regimes:

1. 'unidirectional': Low diversity. All clients share Beta(8.5, 2.0) correlation bias (delta ~ 0.8).
   Gradients on the spurious feature align, testing whether invariance penalties collapse.
2. 'bidirectional': Bimodal shift. Half clients Beta(8.5, 2.0), half Beta(2.0, 8.5) (delta ~ 0.2).
   Creates opposing gradient directions on the spurious background feature.
3. 'extreme': High diversity. All clients drawn from Beta(0.5, 0.5) (U-shaped distribution).
   Some clients have strong positive correlation, others strong negative, maximizing inter-client conflict.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Ensure fedig root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.config import ExperimentConfig
from fedig.logging import WandbLogger
from fedig.training.centralized_runner import run_centralized_training
from fedig.training.federated_runner import run_federated_training


def parse_args():
    parser = argparse.ArgumentParser(description="Environmental Diversity Spectrum Experiment on Waterbirds")
    parser.add_argument(
        "--config-file",
        type=str,
        default="configs/best_waterbirds.json",
        help="Path to JSON file containing best hyperparameters per method",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="fedig,fedavg,fedsr,fediir,vrex",
        help="Comma-separated list of methods to evaluate",
    )
    parser.add_argument(
        "--skew-modes",
        type=str,
        default="unidirectional,bidirectional,extreme",
        help="Comma-separated list of skew diversity modes",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated list of integer random seeds",
    )
    parser.add_argument("--clients", type=int, default=15, help="Number of federated clients")
    parser.add_argument("--rounds", type=int, default=100, help="Communication rounds / epochs")
    parser.add_argument("--eval-every", type=int, default=5, help="Evaluate every N rounds")
    parser.add_argument("--batch-size", type=int, default=64, help="Client minibatch size")
    parser.add_argument("--data-dir", type=str, default=None, help="Root dataset storage directory")
    parser.add_argument("--wandb-project", type=str, default="fedig-diversity-spectrum", help="W&B project name")
    parser.add_argument("--no-log", action="store_true", help="Disable W&B logging")
    parser.add_argument("--output-json", type=str, default=None, help="Path to save experiment results as JSON")
    return parser.parse_args()


def main():
    args = parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    skew_modes = [s.strip() for s in args.skew_modes.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Load tuned hyperparameters
    best_configs = {}
    if args.config_file and os.path.isfile(args.config_file):
        with open(args.config_file, "r") as f:
            best_configs = json.load(f)
        print(f"Loaded tuned hyperparameters from: {args.config_file}")
    else:
        print(f"Warning: Config file '{args.config_file}' not found, using defaults.")

    print("=" * 80)
    print(" Experiment A: Environmental Diversity Spectrum on Waterbirds")
    print("=" * 80)
    print(f"  Methods:    {methods}")
    print(f"  Regimes:    {skew_modes}")
    print(f"  Seeds:      {seeds}")
    print(f"  Clients:    {args.clients} | Rounds: {args.rounds} | Batch Size: {args.batch_size}")
    print("=" * 80)

    # Store all per-run records
    records = []

    for mode in skew_modes:
        print(f"\n{'=' * 80}")
        print(f" >>> Diversity Regime: {mode.upper()}")
        print(f"{'=' * 80}")

        for m in methods:
            m_params = best_configs.get(m, {})
            print(f"\n  Evaluating {m:<8} across {len(seeds)} seeds...")

            for s in seeds:
                cfg_kwargs = {
                    "method": m,
                    "model": "resnet18",  # Automatically routes to MLP when 2048-dim embeddings are loaded
                    "dataset": "waterbirds",
                    "num_clients": args.clients,
                    "rounds": args.rounds,
                    "eval_every": args.eval_every,
                    "batch_size": args.batch_size,
                    "seed": s,
                    "data_dir": args.data_dir,
                    "skew_mode": mode,
                    "no_log": args.no_log,
                    "wandb_project": args.wandb_project,
                    "wandb_group": f"diversity_{mode}_{m}",
                    "wandb_name": f"{mode}_{m}_seed_{s}",
                    "wandb_tags": ["diversity_spectrum", mode, m, f"seed_{s}"],
                }
                cfg_kwargs.update(m_params)
                cfg_kwargs["rounds"] = args.rounds
                if m == "vrex":
                    cfg_kwargs["epochs"] = args.rounds

                config = ExperimentConfig(**cfg_kwargs)
                logger = WandbLogger(config) if not config.no_log else None

                try:
                    if m == "vrex":
                        results = run_centralized_training(config, logger=logger)
                    else:
                        results = run_federated_training(config, logger=logger)

                    test_acc = results["test_acc"]
                    test_wga = results.get("test_wga", 0.0)
                    val_wga = results.get("best_val_wga", 0.0)
                    best_round = results.get("best_round", results.get("best_epoch", 0))

                    print(
                        f"    [Seed {s}] Round {best_round:3d}: "
                        f"Val WGA = {val_wga:.4f} | "
                        f"Test WGA = {test_wga:.4f} | "
                        f"Test Acc = {test_acc:.4f}"
                    )

                    records.append(
                        {
                            "skew_mode": mode,
                            "method": m,
                            "seed": s,
                            "test_acc": float(test_acc),
                            "test_wga": float(test_wga),
                            "val_wga": float(val_wga),
                            "best_round": int(best_round),
                        }
                    )
                except Exception as e:
                    print(f"    [Seed {s}] Failed with error: {e}", file=sys.stderr)
                finally:
                    if logger is not None:
                        logger.finish()

    # Summary Analysis & Comparative Tables
    print("\n" + "=" * 95)
    print(" SUMMARY: ENVIRONMENTAL DIVERSITY SPECTRUM RESULTS")
    print("=" * 95)

    for mode in skew_modes:
        print(f"\n--- Regime: {mode.upper()} ---")
        print(
            f"{'Method':<10} | {'Test WGA (Mean ± Std)':<24} | {'Test Acc (Mean ± Std)':<24} | "
            f"{'Min WGA':<9} | {'Max WGA':<9} | {'Δ vs FedAvg':<12}"
        )
        print("-" * 95)

        # Baseline FedAvg reference in this regime
        fedavg_wgas = [r["test_wga"] for r in records if r["skew_mode"] == mode and r["method"] == "fedavg"]
        fedavg_mean_wga = np.mean(fedavg_wgas) if fedavg_wgas else None

        for m in methods:
            m_records = [r for r in records if r["skew_mode"] == mode and r["method"] == m]
            if not m_records:
                continue

            wgas = np.array([r["test_wga"] for r in m_records]) * 100
            accs = np.array([r["test_acc"] for r in m_records]) * 100

            wga_mean = np.mean(wgas)
            wga_std = np.std(wgas, ddof=1) if len(wgas) > 1 else 0.0
            acc_mean = np.mean(accs)
            acc_std = np.std(accs, ddof=1) if len(accs) > 1 else 0.0

            delta_str = "—"
            if fedavg_mean_wga is not None and m != "fedavg":
                delta = wga_mean - (fedavg_mean_wga * 100)
                sign = "+" if delta > 0 else ""
                delta_str = f"{sign}{delta:5.2f}%"

            print(
                f"{m:<10} | {wga_mean:6.2f}% ± {wga_std:4.2f}%          | "
                f"{acc_mean:6.2f}% ± {acc_std:4.2f}%          | "
                f"{wgas.min():6.2f}%  | {wgas.max():6.2f}%  | {delta_str:<12}"
            )

    # Save output JSON if requested
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump({"arguments": vars(args), "records": records}, f, indent=2)
        print(f"\nExperiment records saved to: {args.output_json}")


if __name__ == "__main__":
    main()
