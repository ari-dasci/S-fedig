"""Standalone CLI runner for federated training experiments."""

import argparse
import sys
from pathlib import Path

# Ensure fedig root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedig.config import ExperimentConfig, get_dataset_metadata
from fedig.logging import WandbLogger
from fedig.training.federated_runner import run_federated_training


def main():
    parser = argparse.ArgumentParser(description="FedIG Standalone Federated Runner")
    parser.add_argument("--method", type=str, default="fedig", choices=["fedig", "fedavg", "fedsr", "fediir"])
    parser.add_argument(
        "--model",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "resnet18", "efficientnet_b0", "efficientnet"],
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
    parser.add_argument("--clients", type=int, default=2)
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
        help="Validation split source ('target' held-out from test domain, 'train' from training clients)",
    )
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-client", type=int, default=None, help="Cap training samples per client")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Root directory for datasets (defaults to DATA_DIR env or ./data)",
    )
    parser.add_argument(
        "--skew-mode",
        type=str,
        default="unidirectional",
        choices=["unidirectional", "bidirectional", "extreme"],
        help="Client correlation skew mode for Waterbirds (unidirectional, bidirectional, extreme)",
    )
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)

    # FedIG specific
    parser.add_argument("--mu", type=float, default=0.05)
    parser.add_argument("--lambda-min", type=float, default=-10.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--use-projection", action="store_true", default=True)

    # FedSR specific
    parser.add_argument("--z-dim", type=int, default=128)
    parser.add_argument("--l2r-coeff", type=float, default=1e-2)
    parser.add_argument("--cmi-coeff", type=float, default=5e-4)

    # FedIIR specific
    parser.add_argument("--gamma", type=float, default=1.0)

    # Logging
    parser.add_argument("--pretrained", action="store_true", default=False, help="Use ImageNet pretrained weights")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="fedig")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)

    args = parser.parse_args()

    image_shape, num_classes = get_dataset_metadata(args.dataset)

    clients = (
        4
        if (args.clients == 2 and args.dataset == "fed_isic2019")
        else (3 if (args.clients == 2 and args.dataset in ("camelyon17", "pacs")) else args.clients)
    )
    test_domain = args.test_domain or (
        "5" if args.dataset == "fed_isic2019" else ("cartoon" if args.dataset == "pacs" else None)
    )
    model = args.model
    if args.dataset == "fed_isic2019" and model == "simple_cnn":
        model = "efficientnet_b0"
    elif args.dataset in ("pacs", "vlcs") and model == "simple_cnn":
        model = "resnet18"

    config = ExperimentConfig(
        method=args.method,
        model=model,
        pretrained=args.pretrained,
        dataset=args.dataset,
        num_clients=clients,
        rounds=args.rounds,
        batch_size=args.batch_size,
        samples_per_client=args.samples_per_client,
        eval_every=args.eval_every,
        seed=args.seed,
        data_dir=args.data_dir,
        test_domain=test_domain,
        val_source=args.val_source,
        skew_mode=args.skew_mode,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        image_shape=image_shape,
        num_classes=num_classes,
        mu=args.mu,
        lambda_min=args.lambda_min,
        beta=args.beta,
        use_projection=args.use_projection,
        z_dim=args.z_dim,
        l2r_coeff=args.l2r_coeff,
        cmi_coeff=args.cmi_coeff,
        gamma=args.gamma,
        no_log=args.no_log,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        wandb_name=args.wandb_name,
    )

    logger = WandbLogger(config) if not args.no_log else None
    try:
        results = run_federated_training(config, logger=logger)
        print(
            f"Federated training complete! Best val acc: {results['best_val_acc']:.4f}, test acc at best val: {results['test_acc']:.4f} at round {results['best_round']}"
        )
    finally:
        if logger is not None:
            logger.finish()


if __name__ == "__main__":
    main()
