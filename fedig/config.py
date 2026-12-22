"""Configuration schemas for FedIG framework."""

import math
from dataclasses import dataclass, field
from typing import Literal

# Upper bound for the default number of rounds fused into one jitted ``lax.scan`` call (bounds HBM used by
# the stacked uint8 input block and the prefetch queue).
MAX_DEFAULT_ROUNDS_PER_STEP = 32

# DomainBed-style image-folder datasets (leave-one-domain-out, training-domain validation, one client per training
# domain); each has a ``DomainBedSpec`` registered in ``fedig.data.DOMAINBED_SPECS``.
DOMAINBED_DATASETS = ("pacs", "vlcs")
SYNTH_DATASETS = ("synth01",)
TEST_ENV_DATASETS = ("irm_prob_colored_mnist", *SYNTH_DATASETS)  # val_source="test_env" (IRM / V-REx selection)
DOMAINBED_NUM_DOMAINS = {"pacs": 4, "vlcs": 4}
DEFAULT_TEST_DOMAIN = {
    "pacs": "cartoon",
    "vlcs": "VOC2007",
    "civil_comments": "male_nontoxic",  # Env 1 of Salaudeen et al. (inverse line, R = -0.47)
}


def get_dataset_metadata(dataset: str) -> tuple[tuple[int, int, int], int]:
    """Return default (image_shape, num_classes) for a dataset."""
    return {
        "pacs": ((224, 224, 3), 7),
        "vlcs": ((224, 224, 3), 5),
        "waterbirds": ((64, 64, 3), 2),
        "synth01": ((64, 64, 3), 2),
    }.get(dataset, ((28, 28, 3), 2))


def default_rounds_per_step(eval_every: int, total_steps: int, cap: int = MAX_DEFAULT_ROUNDS_PER_STEP) -> int:
    """Largest divisor of gcd(eval_every, total_steps) that is <= cap, so every eval round ends a fused block."""
    g = math.gcd(max(eval_every, 1), max(total_steps, 1))
    return max(d for d in range(1, min(g, cap) + 1) if g % d == 0)


@dataclass
class ExperimentConfig:
    """General experiment configuration."""

    # Method & Model
    method: Literal["fedig", "fedavg", "fedsr", "fediir", "vrex"] = "fedig"
    model: Literal["simple_cnn", "resnet18", "resnet50", "resnet50_v1", "mlp"] = "simple_cnn"
    precision: Literal["float32", "bfloat16"] = "bfloat16"
    pretrained: bool = False
    norm_type: Literal["batch_norm", "group_norm"] = "batch_norm"  # ResNet-18 normalization layers
    freeze_bn: bool = False  # Use BatchNorm running statistics during training too (DomainBed-style)
    remat: bool = False  # Rematerialize ResNet stages (trades ~30% compute for activation memory)

    # Dataset & Partitioning
    dataset: Literal[
        "irm_prob_colored_mnist",
        "pacs",
        "vlcs",
        "civil_comments",
        "waterbirds",
        "synth01",
        "synthetic",
    ] = "irm_prob_colored_mnist"
    # Held-out domain, e.g. "cartoon" for PACS, "VOC2007" for VLCS, "male_nontoxic" for CivilComments.
    test_domain: str | None = None
    # PACS / VLCS inputs: "images" (end-to-end) or frozen ResNet-18 "embeddings" (MLP head); "auto" resolves to
    # "images" for DomainBed datasets and "embeddings" for CivilComments.
    input_mode: Literal["auto", "embeddings", "images"] = "auto"
    # Colored MNIST / synth01 "test_env": the IRM / V-REx protocol, selecting on min(env 0, env 1, whole test environment)
    val_source: Literal["train_domain", "test_env"] = "train_domain"
    loss_type: Literal["cross_entropy", "focal"] = "cross_entropy"
    num_clients: int | None = None
    batch_size: int = 64
    eval_batch_size: int = 256
    num_classes: int = 2
    image_shape: tuple[int, int, int] = (28, 28, 3)
    normalize_imagenet: bool = True
    # On-device training augmentation (images only; never applied to embeddings); "auto" = domainbed for
    # PACS/VLCS, else none.
    augmentation: Literal["auto", "none", "domainbed"] = "auto"

    # Federated / Training Loop
    rounds: int = 100
    rounds_per_step: int | None = None  # Rounds fused per jitted call; default derived from eval_every / rounds
    seed: int = 42
    eval_every: int = 5
    model_selection_metric: Literal["val_loss_ema", "val_loss", "val_acc", "val_wga", "val_bal_acc"] = "val_acc"
    # Only evaluations at step >= fraction * total steps can be selected (None: 0.5 for CelebA / Spawrious, where an
    # early near-chance model scores ~50% worst-group accuracy and would beat ERM; 0 elsewhere).
    selection_start_fraction: float | None = None
    val_loss_ema_alpha: float = 0.2

    # Optimization
    optimizer: Literal["adam", "sgd"] = "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0  # Coupled L2: adds 2 * weight_decay * params to the aggregated gradient
    lr_schedule: Literal["constant", "cosine"] = "cosine"  # cosine decays to 0 over lr_decay_rounds
    warmup_rounds: int = 0  # Linear warmup from 0 to learning_rate
    # Schedule horizon (None: total_steps). Set explicitly when training stops before the horizon the sweep used
    # (Colored MNIST test_env: seeds train to the sweep's best_round on the sweep's schedule).
    lr_decay_rounds: int | None = None
    grad_clip_norm: float | None = None  # Global-norm clipping of the aggregated gradient (before weight decay)
    # FedIG / V-REx: train without the penalty (FedIG: uniform lambdas, V-REx: weight 1) before this round, as IRM / V-REx
    penalty_anneal_rounds: int = 0

    # Dataset specific parameters
    data_dir: str | None = None
    samples_per_client: int | None = None
    val_fraction: float = 0.2  # held-out fraction of each training domain used for validation (model selection)
    beta_alpha: float = 8.5
    beta_beta: float = 2.0
    # Waterbirds client correlation skew (extreme U-shaped Beta(0.5, 0.5) partitioning).
    skew_mode: Literal["extreme"] = "extreme"
    data_workers: int = 0  # Number of multi-process workers for Grain (0 = in-process)
    data_threads: int = 4  # Number of reader threads for Grain prefetching (background async I/O)
    data_prefetch: int = 4  # Buffer size for Grain prefetching (and fused blocks queued on device)
    max_samples_eval: int | None = None  # Cap evaluation set size for ultra-fast validation during sweeps
    eval_test_always: bool = False  # If False, only evaluates test split on improvements and final round

    # Logging (Weights & Biases only)
    no_log: bool = False
    wandb_project: str = "fedig"
    wandb_group: str | None = None
    wandb_name: str | None = None
    wandb_tags: list[str] = field(default_factory=list)
    wandb_mode: Literal["online", "offline", "disabled"] = "online"

    # Method-specific parameters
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

    @property
    def total_steps(self) -> int:
        """Number of training steps: epochs for centralized V-REx, communication rounds otherwise."""
        return self.epochs if self.method == "vrex" else self.rounds

    @property
    def lr_horizon(self) -> int:
        """Rounds over which the learning-rate schedule decays (``lr_decay_rounds``, else ``total_steps``)."""
        return self.lr_decay_rounds if self.lr_decay_rounds is not None else self.total_steps

    def __post_init__(self) -> None:
        default_shape, default_classes = get_dataset_metadata(self.dataset)
        if self.num_classes == 2 and default_classes != 2:
            self.num_classes = default_classes
        if self.image_shape == (28, 28, 3) and default_shape != (28, 28, 3):
            self.image_shape = default_shape
        if self.num_clients is None:
            defaults = {"civil_comments": 15}
            defaults.update({d: n - 1 for d, n in DOMAINBED_NUM_DOMAINS.items()})
            self.num_clients = defaults.get(self.dataset, 2)
        if self.dataset in DOMAINBED_DATASETS:  # DomainBed leave-one-domain-out benchmarks
            if self.test_domain is None:
                self.test_domain = DEFAULT_TEST_DOMAIN[self.dataset]
            if self.batch_size == 64:
                self.batch_size = 32
            if self.eval_batch_size == 256:
                self.eval_batch_size = 64
            if self.input_mode == "auto":
                self.input_mode = "images"  # "embeddings": frozen ImageNet ResNet-18 features + MLP head
        if self.dataset == "civil_comments":  # frozen DistilBERT embeddings + MLP head, 16 groups leave-one-out
            if self.input_mode == "images":
                raise ValueError("civil_comments only has (DistilBERT) embeddings")
            self.input_mode = "embeddings"
            if self.test_domain is None:
                self.test_domain = DEFAULT_TEST_DOMAIN["civil_comments"]
            if self.model == "simple_cnn":
                self.model = "mlp"
            if self.batch_size == 64:
                self.batch_size = 32
        if self.selection_start_fraction is None:
            self.selection_start_fraction = 0.0
        if self.val_source == "test_env":
            if self.dataset not in TEST_ENV_DATASETS:
                raise ValueError(f"val_source='test_env' is only defined for {TEST_ENV_DATASETS}, not {self.dataset}")
            # The sweep objective must be the protocol's score too: val_acc would rank trials by pooled accuracy.
            if self.model_selection_metric not in ("val_acc", "val_wga"):
                raise ValueError(f"val_source='test_env' selects on val_wga, not {self.model_selection_metric}")
            self.model_selection_metric = "val_wga"
        # synth01: the small CNN only ever learns the background (Blender shapes model zoo)
        if self.dataset in (*DOMAINBED_DATASETS, *SYNTH_DATASETS) and self.model == "simple_cnn":
            self.model = "resnet18"
        if self.dataset in ("irm_prob_colored_mnist", "synthetic"):
            self.normalize_imagenet = False
        if self.augmentation == "auto":
            self.augmentation = "domainbed" if self.dataset in DOMAINBED_DATASETS else "none"

        if self.warmup_rounds < 0 or self.penalty_anneal_rounds < 0:
            raise ValueError("warmup_rounds and penalty_anneal_rounds must be >= 0")
        if self.lr_schedule == "cosine" and self.warmup_rounds >= self.lr_horizon:
            raise ValueError(f"warmup_rounds={self.warmup_rounds} must be below the decay horizon {self.lr_horizon}")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ValueError(f"grad_clip_norm must be positive, got {self.grad_clip_norm}")

        if self.rounds_per_step is None:
            self.rounds_per_step = default_rounds_per_step(self.eval_every, self.total_steps)
        elif self.eval_every % self.rounds_per_step or self.total_steps % self.rounds_per_step:
            raise ValueError(
                f"rounds_per_step={self.rounds_per_step} must divide eval_every={self.eval_every} "
                f"and the number of training steps ({self.total_steps})."
            )
