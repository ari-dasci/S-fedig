"""Main entrypoint for fedig CLI."""

import sys

from scripts.run_federated import main as federated_main


def main():
    if len(sys.argv) == 1:
        # Default quick verification message if no args
        print("FedIG: Federated Domain Generalization in JAX / Flax NNX.")
        print("Run with --help to see available options, or invoke scripts/run_federated.py")
        sys.exit(0)
    federated_main()


if __name__ == "__main__":
    main()
