"""Training runners for FedIG and baselines."""

from fedig.training.centralized_runner import run_centralized_training
from fedig.training.federated_runner import run_federated_training

__all__ = [
    "run_centralized_training",
    "run_federated_training",
]
