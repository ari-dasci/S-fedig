"""Configuration schemas for FedIG framework."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ExperimentConfig:
    """General experiment configuration."""

    # Method & Model
    method: Literal["fedig", "fedavg", "fedsr", "fediir", "vrex"] = "fedig"
    model: Literal["simple_cnn", "resnet18"] = "simple_cnn"

    # Dataset & Partitioning
    dataset: Literal[
        "irm_prob_colored_mnist",
        "prob_colored_mnist",
        "pacs",
        "vlcs",
        "waterbirds",
        "synthetic",
    ] = "irm_prob_colored_mnist"
    test_domain: str | None = None  # e.g. "sketch" for PACS, "VOC2007" for VLCS
    num_clients: int = 2
    batch_size: int = 64
    eval_batch_size: int = 256
    num_classes: int = 2
    image_shape: tuple[int, int, int] = (28, 28, 3)

    # Federated / Training Loop
    rounds: int = 100
    seed: int = 42
    eval_every: int = 5

    # Optimization
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0

    # Dataset specific parameters
    data_dir: str | None = None
    samples_per_client: int | None = None
    beta_alpha: float = 8.5
    beta_beta: float = 2.0

    # Logging (Weights & Biases only)
    no_log: bool = False
    wandb_project: str = "fedig"
    wandb_group: str | None = None
    wandb_name: str | None = None
    wandb_tags: list[str] = field(default_factory=list)
    wandb_mode: Literal["online", "offline", "disabled"] = "online"

    # Method-specific parameters (populated per method)
    # FedIG
    mu: float = 0.05
    lambda_min: float = -10.0
    beta: float = 0.5  # momentum
    use_projection: bool = True

    # FedSR
    z_dim: int = 128
    l2r_coeff: float = 1e-2
    cmi_coeff: float = 5e-4
    stats_momentum: float = 0.9

    # FedIIR
    gamma: float = 1.0

    # V-REx (Centralized)
    variance_weight: float = 1.0
    epochs: int = 100
