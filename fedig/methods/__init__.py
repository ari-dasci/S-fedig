"""Methods package for federated domain generalization algorithms and baselines."""

from fedig.methods.base import (
    ISIC2019_FLAMBY_ALPHA,
    BaseFederatedMethod,
    compute_accuracy,
    compute_loss,
    cross_entropy_loss,
    evaluate_model,
    weighted_focal_loss,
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
    "compute_loss",
    "compute_vrex_loss",
    "cross_entropy_loss",
    "evaluate_model",
    "weighted_focal_loss",
    "ISIC2019_FLAMBY_ALPHA",
]
