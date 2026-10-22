"""Methods package for federated domain generalization algorithms and baselines."""

from fedig.methods.base import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    ISIC2019_FLAMBY_ALPHA,
    BaseFederatedMethod,
    TrainState,
    compute_accuracy,
    compute_loss,
    cross_entropy_loss,
    preprocess_model_input,
    weighted_focal_loss,
)
from fedig.methods.fedavg import FedAvg
from fedig.methods.fedig import FedIG, FedIGState
from fedig.methods.fediir import FedIIR
from fedig.methods.fedsr import FedSR, FedSRState
from fedig.methods.vrex import CentralizedVReX, vrex_objective

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ISIC2019_FLAMBY_ALPHA",
    "BaseFederatedMethod",
    "CentralizedVReX",
    "FedAvg",
    "FedIG",
    "FedIGState",
    "FedIIR",
    "FedSR",
    "FedSRState",
    "TrainState",
    "compute_accuracy",
    "compute_loss",
    "cross_entropy_loss",
    "preprocess_model_input",
    "vrex_objective",
    "weighted_focal_loss",
]
