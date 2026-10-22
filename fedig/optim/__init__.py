"""Optimization utilities for FedIG."""

from fedig.optim.simplex import (
    apply_lambda_momentum,
    compute_kkt_lambdas,
    project_to_bounded_simplex,
)

__all__ = [
    "apply_lambda_momentum",
    "compute_kkt_lambdas",
    "project_to_bounded_simplex",
]
