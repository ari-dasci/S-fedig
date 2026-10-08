"""Optimization utilities for FedIG."""

from fedig.optim.schedulers import (
    cosine_annealed_lambda_min,
    get_lr_scheduler,
)
from fedig.optim.simplex import (
    apply_lambda_momentum,
    compute_kkt_lambdas,
    project_to_bounded_simplex,
)

__all__ = [
    "apply_lambda_momentum",
    "compute_kkt_lambdas",
    "cosine_annealed_lambda_min",
    "get_lr_scheduler",
    "project_to_bounded_simplex",
]
