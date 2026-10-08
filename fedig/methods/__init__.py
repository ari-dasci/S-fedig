"""Methods package for federated domain generalization algorithms and baselines."""

from fedig.methods.base import (
    BaseFederatedMethod,
    compute_accuracy,
    cross_entropy_loss,
    evaluate_model,
)
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG, FedIGState
from fedig.methods.fediir import FedIIR, FedIIRState
from fedig.methods.fedsr import FedSR, FedSRState
from fedig.methods.vrex import CentralizedVReX, compute_vrex_loss

__all__ = [
    "BaseFederatedMethod",
    "CentralizedVReX",
    "FedAvg",
    "FedIG",
    "FedIGState",
    "FedIIR",
    "FedIIRState",
    "FedSR",
    "FedSRState",
    "compute_accuracy",
    "compute_vrex_loss",
    "cross_entropy_loss",
    "evaluate_model",
]
