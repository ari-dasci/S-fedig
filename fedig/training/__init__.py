"""Training runners for FedIG and baselines."""

from fedig.training.common import build_method, build_model, build_optimizer, make_train_step
from fedig.training.evaluation import EvalResult, EvalSet, evaluate, prepare_eval_set
from fedig.training.runner import run_centralized_training, run_federated_training, run_training

__all__ = [
    "EvalResult",
    "EvalSet",
    "build_method",
    "build_model",
    "build_optimizer",
    "evaluate",
    "make_train_step",
    "prepare_eval_set",
    "run_centralized_training",
    "run_federated_training",
    "run_training",
]
