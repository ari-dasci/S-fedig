"""Configuration schemas for FedIG framework."""

from dataclasses import dataclass, field
from typing import Literal


def get_dataset_metadata(dataset: str) -> tuple[tuple[int, int, int], int]:
    """Return default (image_shape, num_classes) for a dataset."""
    if dataset in ("irm_prob_colored_mnist", "prob_colored_mnist"):
        return (28, 28, 3), 2
    elif dataset == "pacs":
        return (224, 224, 3), 7
    elif dataset == "vlcs":
        return (64, 64, 3), 5
    elif dataset == "waterbirds":
        return (64, 64, 3), 2
    elif dataset == "camelyon17":
        return (96, 96, 3), 2
    elif dataset == "fed_isic2019":
        return (224, 224, 3), 8
    else:
        return (28, 28, 3), 2


@dataclass
class ExperimentConfig:
    """General experiment configuration."""

    # Method & Model
    method: Literal["fedig", "fedavg", "fedsr", "fediir", "vrex"] = "fedig"
    model: Literal["simple_cnn", "resnet18", "efficientnet_b0", "mlp"] = "simple_cnn"
    precision: Literal["float32", "bfloat16"] = "bfloat16"
    pretrained: bool = False

    # Dataset & Partitioning
    dataset: Literal[
        "irm_prob_colored_mnist",
        "prob_colored_mnist",
        "pacs",
        "vlcs",
        "waterbirds",
        "camelyon17",
        "fed_isic2019",
        "synthetic",
    ] = "irm_prob_colored_mnist"
    test_domain: str | None = (
        None  # e.g. "cartoon" for PACS, "VOC2007" for VLCS, "2" for Camelyon17, "5" for fed_isic2019
    )
    val_source: Literal["target", "train"] = "target"
    loss_type: Literal["cross_entropy", "focal"] = "cross_entropy"
    num_clients: int | None = None
    batch_size: int = 64
    eval_batch_size: int = 256
    num_classes: int = 2
    image_shape: tuple[int, int, int] = (28, 28, 3)
    normalize_imagenet: bool = True

    def __post_init__(self) -> None:
        default_shape, default_classes = get_dataset_metadata(self.dataset)
        if self.num_classes == 2 and default_classes != 2:
            self.num_classes = default_classes
        if self.image_shape == (28, 28, 3) and default_shape != (28, 28, 3):
            self.image_shape = default_shape
        if self.num_clients is None:
            if self.dataset == "fed_isic2019":
                self.num_clients = 4
            elif self.dataset in ("pacs", "camelyon17"):
                self.num_clients = 3
            else:
                self.num_clients = 2
        if self.dataset == "pacs":
            if self.test_domain is None:
                self.test_domain = "cartoon"
            if self.batch_size == 64:
                self.batch_size = 32
            if self.eval_batch_size == 256:
                self.eval_batch_size = 64
        if self.dataset in ("pacs", "vlcs", "fed_isic2019") and self.model == "simple_cnn":
            self.model = "resnet18"
        if self.dataset == "fed_isic2019":
            if self.test_domain is None:
                self.test_domain = "5"
            if self.loss_type == "cross_entropy":
                self.loss_type = "focal"
            if self.model_selection_metric == "val_acc":
                self.model_selection_metric = "val_loss_ema"
            if self.batch_size == 64:
                self.batch_size = 16
            if self.eval_batch_size == 256:
                self.eval_batch_size = 64
        if self.dataset in ("irm_prob_colored_mnist", "prob_colored_mnist", "synthetic"):
            self.normalize_imagenet = False

    # Federated / Training Loop
    rounds: int = 100
    seed: int = 42
    eval_every: int = 5
    model_selection_metric: Literal["val_loss_ema", "val_loss", "val_acc", "val_wga"] = "val_acc"
    val_loss_ema_alpha: float = 0.2

    # Optimization
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0

    # Dataset specific parameters
    data_dir: str | None = None
    samples_per_client: int | None = None
    val_fraction: float = 0.2  # held-out fraction of training data for validation (model selection)
    beta_alpha: float = 8.5
    beta_beta: float = 2.0
    skew_mode: Literal["unidirectional", "bidirectional", "extreme"] = "unidirectional"
    data_workers: int = 0  # Number of multi-process workers for Grain (0 = in-process)
    data_threads: int = 4  # Number of reader threads for Grain prefetching (background async I/O)
    data_prefetch: int = 4  # Buffer size for Grain prefetching
    max_samples_eval: int | None = None  # Cap evaluation set size for ultra-fast validation during sweeps
    eval_test_always: bool = False  # If False, only evaluates test split on improvements and final round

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
